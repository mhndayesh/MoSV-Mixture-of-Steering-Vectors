"""Self-settling MoSV experts: the experts pick their own layers, then only routable, well-spaced layers are kept.

Recipe (validated on Qwen3-0.6B / 4B in steering_lab: exp_self_placing_*, exp_scaling_72_matrix, exp_routed_self_placing):
  1. Discovery: a small SwiGLU expert (ff 64) + a learnable gate g_l = sigmoid(alpha_l) on EVERY layer,
         MoE_l(x) + g_l * expert_l(x),   loss = LM loss + lambda * mean(g)   (lambda warmed up over the first 10 steps)
     Layers that really lower the domain loss keep their gate open; importance_l = g_l * ||down_l||_F.
  2. Routability audit: at every layer fit a unit-norm 2-class router (none vs domain) on the MoE input (what the
     router and the expert see) and measure held-out accuracy on domain, general-none and hard-negative tokens.
     Unconstrained settling picked layer 1 on 0.6B, where routing failed -> layers below `min_layer` or with
     min accuracy < `acc_floor` are excluded.
  3. Pick K layers greedily by importance with a minimum spacing (no adjacent clumps). Depth beats width at equal
     parameter count (6 x 256 beat 3 x 512 on the 72-run matrix), so the default is K=6, ff=256.

On Qwen4 the hook sits on each layer's sparse-MoE block (input = the hyper-connection-mixed 2048-d state the router
sees), so the same code serves Qwen3 (dense MLP) and Qwen4 (MoE). Writes settled.json for `mosv.sft_qwen4 --layers-from`.

    python -m mosv.self_settle --model RadixArk/Qwen4-35B-A3B-NVFP4 --data train.jsonl --out /content/work/settled.json
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def select_diverse_layers(scores: list[float], k: int = 3, min_gap: int = 3) -> list[int]:
    """Greedy top-k by score with a minimum layer distance (same rule as steering_lab)."""
    chosen: list[int] = []
    for li in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True):
        if scores[li] <= 0:
            break
        if all(abs(li - c) >= min_gap for c in chosen):
            chosen.append(li)
            if len(chosen) == k:
                break
    return sorted(chosen)


class SettleProbe:
    """One small expert + gate per candidate layer, attached as forward hooks on `layers[l].mlp`."""

    def __init__(self, model, width: int, ff: int = 64, layers: list[int] | None = None, device="cuda", seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        n = len(model.model.layers)
        self.layers = list(range(n)) if layers is None else list(layers)
        self.alpha = torch.zeros(len(self.layers), device=device, requires_grad=True)
        rnd = lambda *s, std: (torch.randn(*s, generator=g) * std).to(device).requires_grad_()  # noqa: E731
        # down starts small but non-zero so every gate gets a gradient from step 1
        self.experts = [(rnd(ff, width, std=0.02), rnd(ff, width, std=0.02), rnd(width, ff, std=0.005)) for _ in self.layers]
        self.hooks = [model.model.layers[li].mlp.register_forward_hook(self._hook(j)) for j, li in enumerate(self.layers)]

    def _hook(self, j: int):
        def add(_m, inputs, output):
            x = inputs[0]
            gw, uw, dw = self.experts[j]
            h = F.silu(x @ gw.to(x.dtype).T) * (x @ uw.to(x.dtype).T)
            return output + torch.sigmoid(self.alpha[j]).to(x.dtype) * (h @ dw.to(x.dtype).T)
        return add

    def expert_params(self) -> list[torch.Tensor]:
        return [t for e in self.experts for t in e]

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks = []

    @torch.no_grad()
    def scores(self) -> tuple[list[float], list[float]]:
        gates = torch.sigmoid(self.alpha).tolist()
        eff = [gates[j] * float(self.experts[j][2].float().norm()) for j in range(len(self.layers))]
        return gates, eff


def discover(model, probe: SettleProbe, batches, loss_fn, steps: int, lr: float = 2e-3, gate_lr: float = 8e-2,
             l1: float = 0.15, warmup: int = 10, log=print) -> tuple[list[float], list[float]]:
    """batches: list of steps, each a list of items; loss_fn(model, item) -> (loss_sum, n_tokens) and runs backward."""
    params = probe.expert_params()
    opt = torch.optim.AdamW([{"params": params, "lr": lr, "weight_decay": 0.01},
                             {"params": [probe.alpha], "lr": gate_lr, "weight_decay": 0.0}])
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot_l, tot_n = 0.0, 0
        for item in batches[step % len(batches)]:
            l, n = loss_fn(model, item)
            tot_l, tot_n = tot_l + l, tot_n + n
        for p in params + [probe.alpha]:
            if p.grad is not None:
                p.grad.div_(max(tot_n, 1))
        (l1 * min(1.0, (step + 1) / warmup) * torch.sigmoid(probe.alpha).mean()).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            g = torch.sigmoid(probe.alpha).detach()
            log(f"[settle] step {step + 1}/{steps} loss={tot_l / max(tot_n, 1):.4f} gates mean={float(g.mean()):.3f} "
                f"max={float(g.max()):.3f} open(>0.5)={int((g > 0.5).sum())}")
    return probe.scores()


@torch.no_grad()
def collect_moe_inputs(model, items, layers: list[int], forward, per_seq: int = 256) -> dict[int, torch.Tensor]:
    """MoE-block inputs of answer tokens (up to `per_seq` evenly spaced per sequence) for every layer, on CPU."""
    store: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
    cur = {}

    def mk(li):
        def hook(_m, args):
            cur[li] = args[0].detach().reshape(-1, args[0].shape[-1])
        return hook

    hooks = [model.model.layers[li].mlp.register_forward_pre_hook(mk(li)) for li in layers]
    try:
        for ids, plen in items:
            cur.clear()
            forward(model, ids)
            t = ids.numel()
            pos = torch.arange(max(plen, 0), t, device=ids.device)
            if pos.numel() > per_seq:
                pos = pos[torch.linspace(0, pos.numel() - 1, per_seq, device=ids.device).long()]
            for li in layers:
                store[li].append(cur[li][pos].float().cpu())
    finally:
        for h in hooks:
            h.remove()
    return {li: torch.cat(v, 0) if v else torch.empty(0) for li, v in store.items()}


def fit_router(xs: torch.Tensor, xn: torch.Tensor, device, iters: int = 60) -> torch.Tensor:
    """Unit-norm 2-class linear router (row 0 = none, row 1 = domain), centroid init + a few Adam steps."""
    xs, xn = F.normalize(xs.to(device), dim=-1), F.normalize(xn.to(device), dim=-1)
    w = torch.stack([F.normalize(xn.mean(0), dim=0), F.normalize(xs.mean(0), dim=0)]).clone().requires_grad_(True)
    x = torch.cat([xn, xs])
    y = torch.cat([torch.zeros(len(xn), dtype=torch.long, device=device), torch.ones(len(xs), dtype=torch.long, device=device)])
    opt = torch.optim.Adam([w], lr=0.05)
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            (F.cross_entropy(x @ w.T * 10.0, y) + 1e-3 * (w ** 2).mean()).backward()
            opt.step()
    return w.detach()


@torch.no_grad()
def router_audit(feats: dict[str, dict[int, torch.Tensor]], layers: list[int], device) -> list[dict]:
    """feats[split][layer]: splits story_tr, none_tr, story_va, none_va, hard_va. Returns per-layer accuracies."""
    out = []
    for li in layers:
        w = fit_router(feats["story_tr"][li], feats["none_tr"][li], device)
        acc = lambda x, cls: float(((F.normalize(x.to(device), dim=-1) @ w.T).argmax(-1) == cls).float().mean()) if len(x) else float("nan")  # noqa: E731
        s, n, h = acc(feats["story_va"][li], 1), acc(feats["none_va"][li], 0), acc(feats["hard_va"][li], 0)
        out.append({"layer": li, "story_acc": round(s, 4), "none_acc": round(n, 4), "hard_neg_acc": round(h, 4),
                    "min_acc": round(min(v for v in (s, n, h) if not math.isnan(v)), 4)})
    return out


def choose_layers(eff: list[float], audit: list[dict] | None, k: int, min_gap: int, min_layer: int, acc_floor: float) -> list[int]:
    acc = {a["layer"]: a["min_acc"] for a in (audit or [])}
    gated = [s if (li >= min_layer and acc.get(li, 1.0) >= acc_floor) else 0.0 for li, s in enumerate(eff)]
    picked = select_diverse_layers(gated, k=k, min_gap=min_gap)
    if len(picked) < k:  # not enough routable layers: relax the floor rather than return fewer experts
        picked = select_diverse_layers([s if li >= min_layer else 0.0 for li, s in enumerate(eff)], k=k, min_gap=min_gap)
    return picked


def iso_param_ff(total_params: int, width: int, k: int, multiple: int = 64) -> int:
    """ff per layer so that k layers x (gate, up, down) x width x ff ~= total_params."""
    return max(multiple, int(round(total_params / (3 * width * k) / multiple)) * multiple)


# ---------------------------------------------------------------------------
# CLI (Qwen4 NVFP4 on one CUDA GPU)
# ---------------------------------------------------------------------------

def _encode_rows(tok, rows, max_tokens: int, device):
    from mosv.sft_experts import encode_sft_example

    out = []
    for prompt, answer in rows:
        enc = encode_sft_example(tok, prompt, answer, max_tokens)
        if enc:
            ids, plen = enc
            out.append((torch.tensor(ids, dtype=torch.long, device=device), plen))
    return out


def _jsonl_pairs(path: str, limit: int, seed: int) -> list[tuple[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "messages" in r and isinstance(r["messages"], list) and len(r["messages"]) >= 2:
                    u = next((m.get("content", "") for m in r["messages"] if m.get("role") == "user"), "")
                    a = next((m.get("content", "") for m in r["messages"] if m.get("role") == "assistant"), "")
                    if u and a:
                        rows.append((u, a))
                        continue
                ans = r.get("reference") or r.get("answer") or r.get("response") or r.get("output")
                if r.get("prompt") and ans:
                    rows.append((r["prompt"], ans))
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-settling MoSV layer discovery (Qwen4 NVFP4)")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--data", required=True, help="domain JSONL (prompt + reference)")
    ap.add_argument("--none-data", default="", help="general JSONL (prompt + answer); hard negatives are always added")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seqs-per-step", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048, help="discovery runs every layer with gradients: keep it short")
    ap.add_argument("--probe-ff", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--ff", type=int, default=256, help="ff recommended for the final experts (written to settled.json)")
    ap.add_argument("--min-gap", type=int, default=3)
    ap.add_argument("--min-layer", type=int, default=2, help="never settle below this layer (PLE sits at layer 1)")
    ap.add_argument("--acc-floor", type=float, default=0.85)
    ap.add_argument("--l1", type=float, default=0.15)
    ap.add_argument("--ple-device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from mosv.qwen4 import load_qwen4
    from mosv.router_story_2cat import HARD_NEG_NONE
    from mosv.sft_qwen4 import CrossEntropy, forward_hidden, shifted_labels, speed_flags

    speed_flags()
    t0 = time.time()
    device = "cuda"
    model, tok = load_qwen4(args.model, device=device, ple_device=args.ple_device)
    width, n_layers = int(model.config.hidden_size), len(model.model.layers)
    ce = CrossEntropy("auto")

    n_disc = args.steps * args.seqs_per_step
    story = _jsonl_pairs(args.data, n_disc + 64, args.seed)
    disc_rows, story_tr, story_va = story[:n_disc], story[n_disc: n_disc + 32], story[n_disc + 32:]
    none_rows = _jsonl_pairs(args.none_data, 64, args.seed) if args.none_data else []
    hard = list(HARD_NEG_NONE)
    none_tr = none_rows[:32] + hard[: len(hard) // 2]
    none_va, hard_va = none_rows[32:], hard[len(hard) // 2:]

    disc = _encode_rows(tok, disc_rows, args.max_tokens, device)
    batches = [disc[i: i + args.seqs_per_step] for i in range(0, len(disc), args.seqs_per_step)]

    def loss_fn(m, item):
        ids, plen = item
        h = forward_hidden(m, ids)
        return ce.backward(h, m.lm_head.weight, shifted_labels(ids, plen))

    probe = SettleProbe(model, width, ff=args.probe_ff, device=device, seed=args.seed)
    gates, eff = discover(model, probe, batches, loss_fn, args.steps, l1=args.l1)
    probe.remove()
    del probe
    torch.cuda.empty_cache()

    fwd = lambda m, ids: forward_hidden(m, ids)  # noqa: E731
    layers = list(range(n_layers))
    feats = {name: collect_moe_inputs(model, _encode_rows(tok, rows, args.max_tokens, device), layers, fwd)
             for name, rows in (("story_tr", story_tr), ("none_tr", none_tr), ("story_va", story_va), ("none_va", none_va), ("hard_va", hard_va))}
    audit = router_audit(feats, layers, device)
    picked = choose_layers(eff, audit, args.k, args.min_gap, args.min_layer, args.acc_floor)
    report = {
        "model": args.model, "layers": picked, "ff": args.ff, "k": args.k,
        "layer_types": [model.config.layer_types[i] for i in picked],
        "gates": [round(g, 4) for g in gates], "importance": [round(s, 5) for s in eff], "router_audit": audit,
        "rule": {"min_gap": args.min_gap, "min_layer": args.min_layer, "acc_floor": args.acc_floor, "l1": args.l1,
                 "steps": args.steps, "seqs_per_step": args.seqs_per_step, "max_tokens": args.max_tokens},
        "seconds": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[settle] picked layers {picked} ({report['layer_types']}) in {report['seconds']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
