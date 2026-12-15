"""Frozen-base MoSV SFT on Qwen4-35B-A3B (NVFP4 experts) for one Linux CUDA GPU (Colab G4 = RTX PRO 6000, sm_120).

    python -m mosv.sft_qwen4 --model RadixArk/Qwen4-35B-A3B-NVFP4 --data train.jsonl --eval-data eval.jsonl \
        --out-dir /content/work/run1 --layers-from /content/work/settled.json --sync-dir /content/drive/MyDrive/mosv/run1

Speed design (what makes it fast on this stack):
  * base frozen + NVFP4 experts (mosv/nvfp4.py): ~19 GB of weights on the GPU, W4A16 Triton grouped GEMMs, backward
    computes only dX (no dW for the 35B base);
  * no graph before the first MoSV layer: every base parameter has requires_grad=False, so autograd records nothing until
    the first expert hook (the PLE n-gram lookup and the early layers run forward-only, automatically);
  * fused linear + cross-entropy for the 248K vocabulary (Liger or Cut-Cross-Entropy; chunked fallback), never
    materialising [T, 248320] logits;
  * gradient checkpointing only above --ckpt-above tokens, only on layers that need gradients;
  * token-budget steps (--tokens-per-step) instead of a fixed example count, disk-backed token cache + 2-batch prefetch;
  * AdamW(fused=True), TF32 allowed, expandable-segments allocator; optional torch.compile of decoder layers (--compile).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from mosv.experts_qwen3 import Steer  # noqa: E402  (same additive expert works on the Qwen4 MoE block input)

DEFAULT_MODEL = "RadixArk/Qwen4-35B-A3B-NVFP4"
DEFAULT_LAYERS = (11, 15, 19, 23, 27, 31)  # placeholder until self-settling picks them (6 x 256: depth beats width)


# ---------------------------------------------------------------------------
# Forward + loss
# ---------------------------------------------------------------------------

def shifted_labels(ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """labels[t] = ids[t+1] for answer tokens, -100 elsewhere (position t predicts token t+1)."""
    lab = torch.full_like(ids, -100)
    lab[:-1] = ids[1:]
    lab[: max(prompt_len - 1, 0)] = -100
    return lab


def shifted_from_token_labels(tok_labels: torch.Tensor) -> torch.Tensor:
    """Convert unshifted per-token labels (-100 on prompt, token_id on assistant) to next-token shifted labels."""
    lab = torch.full_like(tok_labels, -100)
    lab[:-1] = tok_labels[1:]
    return lab


def forward_hidden(model, ids: torch.Tensor) -> torch.Tensor:
    """[T] token ids -> [T, H] final hidden state (after the hyper-connection mixer, before lm_head)."""
    out = model.model(input_ids=ids.unsqueeze(0), use_cache=False)
    return out.last_hidden_state[0]


class CrossEntropy:
    """Sum of next-token CE over valid positions + backward into `hidden`, without [T, V] logits in memory."""

    def __init__(self, mode: str = "auto", chunk: int = 2048):
        self.chunk = chunk
        self.mode = self._pick(mode)
        self._liger_fn = None
        if self.mode == "liger":
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

            self._liger_fn = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    @staticmethod
    def _pick(mode: str) -> str:
        order = ["liger", "cce", "chunked"] if mode == "auto" else [mode]
        for m in order:
            try:
                if m == "liger":
                    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # noqa: F401
                elif m == "cce":
                    from cut_cross_entropy import linear_cross_entropy  # noqa: F401
                return m
            except Exception:  # noqa: BLE001
                continue
        return "chunked"

    def backward(self, hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
        idx = (labels != -100).nonzero().squeeze(-1)
        n = int(idx.numel())
        if n == 0:
            return 0.0, 0
        y = labels[idx]
        if self.mode == "liger":
            loss = self._liger_fn(weight, hidden[idx], y)
            loss.backward()
            return float(loss.detach()), n
        if self.mode == "cce":
            from cut_cross_entropy import linear_cross_entropy

            loss = linear_cross_entropy(hidden[idx], weight, y, reduction="sum")
            loss.backward()
            return float(loss.detach()), n
        # chunked: exact, O(chunk * V) memory, one backward through the model at the end
        d_hidden = torch.zeros_like(hidden)
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        h_det = hidden.detach()
        for s in range(0, n, self.chunk):
            j = idx[s: s + self.chunk]
            hc = h_det[j].requires_grad_(True)
            loss = F.cross_entropy(F.linear(hc, weight).float(), labels[j], reduction="sum")
            loss.backward()
            d_hidden[j] = hc.grad.to(d_hidden.dtype)
            total += loss.detach()
        hidden.backward(d_hidden)
        return float(total), n

    @staticmethod
    @torch.no_grad()
    def evaluate(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk: int = 2048) -> tuple[float, int]:
        idx = (labels != -100).nonzero().squeeze(-1)
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for s in range(0, int(idx.numel()), chunk):
            j = idx[s: s + chunk]
            total += F.cross_entropy(F.linear(hidden[j], weight).float(), labels[j], reduction="sum")
        return float(total), int(idx.numel())


def set_checkpointing(model, first_layer: int, on: bool, every: int = 1) -> None:
    """Checkpoint only layers >= first_layer. every=1 checkpoints all; every=2 checkpoints every 2nd layer."""
    for i, layer in enumerate(model.model.layers):
        layer.gradient_checkpointing = bool(on and i >= first_layer and ((i - first_layer) % max(every, 1) == 0))


def enable_checkpointing_support(model) -> None:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # HF checkpoints only in train mode; this model has no dropout, so numerics are unchanged
    set_checkpointing(model, 0, False)


def speed_flags() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _apply_chat(tok, msgs: list[dict], add_gen: bool) -> list[int]:
    try:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_gen, enable_thinking=False)
    except TypeError:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_gen)
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    elif isinstance(out, dict):
        out = out["input_ids"]
    return list(out)


def encode_row_exact(tok, row: dict, max_tokens: int) -> tuple[list[int], list[int]] | None:
    """Encode either multi-turn `messages` or single-turn `prompt`/`reference` into (ids, unshifted_labels)."""
    if "messages" in row and isinstance(row["messages"], list):
        msgs = [m for m in row["messages"] if m.get("role") and m.get("content")]
        if len(msgs) < 2:
            return None
        full_ids = _apply_chat(tok, msgs, add_gen=False)
        labels = [-100] * len(full_ids)
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                start = len(_apply_chat(tok, msgs[:i], add_gen=True))
                end = len(_apply_chat(tok, msgs[: i + 1], add_gen=False))
                for t in range(start, min(end, len(full_ids))):
                    labels[t] = full_ids[t]
    else:
        prompt = str(row.get("prompt") or "").strip()
        ans = str(row.get("reference") or row.get("answer") or row.get("response") or row.get("output") or "").strip()
        if not prompt or not ans:
            return None
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}]
        start = len(_apply_chat(tok, msgs[:1], add_gen=True))
        full_ids = _apply_chat(tok, msgs, add_gen=False)
        labels = [-100] * len(full_ids)
        for t in range(start, len(full_ids)):
            labels[t] = full_ids[t]

    if len(full_ids) > max_tokens:
        full_ids = full_ids[:max_tokens]
        labels = labels[:max_tokens]
    n_tgt = sum(1 for y in labels if y != -100)
    if n_tgt < 16:
        return None
    return full_ids, labels


class Qwen4TokenDataset:
    """Disk-cached (ids, unshifted_labels) dataset supporting both multi-turn novels and single-turn stories."""

    def __init__(self, items: list[tuple[torch.Tensor, torch.Tensor, int]]):
        self.items = items  # (ids_1d_int32, labels_1d_int32, n_target_tokens)

    def __len__(self) -> int:
        return len(self.items)

    def target_len(self, i: int) -> int:
        return self.items[i][2]

    def total_target_tokens(self) -> int:
        return sum(x[2] for x in self.items)

    def max_seq_len(self) -> int:
        return max((int(x[0].numel()) for x in self.items), default=0)

    def get_item(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        ids, lbl, tlen = self.items[i]
        return ids.long(), lbl.long(), int(ids.numel()), tlen


def token_cache(paths, model_dir, tok, cache_dir: Path, tag: str, max_tokens: int, max_examples: int = 0, seed: int = 42):
    import hashlib

    cache_dir.mkdir(parents=True, exist_ok=True)
    sig_parts = [str(model_dir), str(max_tokens), str(max_examples), str(seed), "mt_v1"]
    for p in paths:
        pp = Path(p)
        sig_parts.append(f"{pp.resolve()}:{pp.stat().st_size}:{int(pp.stat().st_mtime)}")
    sig = hashlib.sha1("|".join(sig_parts).encode()).hexdigest()[:12]
    cpath = cache_dir / f"{tag}_{sig}.pt"
    if cpath.exists():
        return Qwen4TokenDataset(torch.load(cpath, map_location="cpu", weights_only=False))

    raw_rows = []
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))
    if max_examples and len(raw_rows) > max_examples:
        random.Random(seed).shuffle(raw_rows)
        raw_rows = raw_rows[:max_examples]

    items: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for r in raw_rows:
        enc = encode_row_exact(tok, r, max_tokens)
        if enc is None:
            continue
        ids, lbl = enc
        tlen = sum(1 for y in lbl if y != -100)
        items.append((torch.tensor(ids, dtype=torch.int32), torch.tensor(lbl, dtype=torch.int32), tlen))
    torch.save(items, cpath)
    return Qwen4TokenDataset(items)


def token_budget_steps(ds, order: list[int], tokens_per_step: int) -> list[list[int]]:
    steps, cur, cur_tok = [], [], 0
    for i in order:
        cur.append(i)
        cur_tok += ds.target_len(i)
        if cur_tok >= tokens_per_step:
            steps.append(cur)
            cur, cur_tok = [], 0
    if cur:
        steps.append(cur)
    return steps


def background_copy(files: list[Path], dest: Path | None) -> None:
    if dest is None:
        return

    def run():
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.exists():
                shutil.copy2(f, dest / f.name)

    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_layers(args) -> tuple[int, ...]:
    if args.layers_from:
        return tuple(int(x) for x in json.loads(Path(args.layers_from).read_text(encoding="utf-8"))["layers"])
    if args.layers:
        return tuple(int(x) for x in args.layers.split(",") if x.strip())
    return DEFAULT_LAYERS


def main() -> None:
    ap = argparse.ArgumentParser(description="MoSV SFT on Qwen4-35B-A3B NVFP4 (single CUDA GPU)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--eval-data", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sync-dir", default="", help="copy checkpoints + log here after every save (e.g. Google Drive)")
    ap.add_argument("--layers", default="")
    ap.add_argument("--layers-from", default="", help="settled.json written by mosv.self_settle")
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--classes", default="none,story")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--tokens-per-step", type=int, default=65536, help="target tokens per optimizer step")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=26624)
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--ckpt-above", type=int, default=12288, help="gradient checkpointing for sequences longer than this")
    ap.add_argument("--loss", default="auto", choices=["auto", "liger", "cce", "chunked"])
    ap.add_argument("--experts-impl", default="triton", choices=["triton", "torch"])
    ap.add_argument("--ple-device", default="cuda", help="cuda (fast, +20 GB VRAM) or cpu")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--compile", action="store_true", help="torch.compile each decoder layer (experimental)")
    ap.add_argument("--max-mlp-ratio", type=float, default=0.08, help="hard runtime ||Expert|| / ||Base MoE|| cap (0=off)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--keep-last-steps", type=int, default=2)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-weights", default="")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (benchmarks)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from mosv.qwen4 import load_qwen4, resolve
    from mosv.sft_experts import load_expert_weights_, save_checkpoint

    speed_flags()
    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync = Path(args.sync_dir) if args.sync_dir else None
    model_dir = resolve(args.model)
    model, tok = load_qwen4(str(model_dir), device=device, ple_device=args.ple_device, attn=args.attn, experts_impl=args.experts_impl)

    cache_dir = out_dir / "_token_cache"
    train_ds = token_cache(args.data, model_dir, tok, cache_dir, "train", args.max_tokens, args.max_examples, args.seed)
    eval_ds = token_cache([args.eval_data], model_dir, tok, cache_dir, "eval", args.max_tokens, 0, args.seed) if args.eval_data else None
    print(f"[sft4] train={len(train_ds):,} ex, {train_ds.total_target_tokens() / 1e6:.2f}M target tok, max_seq={train_ds.max_seq_len():,}", flush=True)

    layers = parse_layers(args)
    first = min(layers)
    width = int(model.config.hidden_size)
    steer = Steer(
        classes=args.classes.split(","), width=width, device=device, ff=args.ff, layers=layers,
        seed=args.seed, force_expert=1, max_mlp_ratio=args.max_mlp_ratio,
    )
    steer.track_envelope = args.max_mlp_ratio > 0.0
    steer.attach(model)
    params = steer.parameters()
    print(f"[sft4] experts on layers {list(layers)} ({[model.config.layer_types[l] for l in layers]}), ff={args.ff}, "
          f"max_mlp_ratio={args.max_mlp_ratio}, {sum(p.numel() for p in params) / 1e6:.2f}M trainable params", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), fused=True)
    enable_checkpointing_support(model)
    if args.compile:
        for i, layer in enumerate(model.model.layers):
            layer.compile(dynamic=True)
    ce = CrossEntropy(args.loss)
    print(f"[sft4] loss={ce.mode} experts_impl={args.experts_impl} ple={args.ple_device} ckpt_above={args.ckpt_above}", flush=True)

    start_step, best_eval = 0, float("inf")
    if args.resume:
        ck = load_expert_weights_(steer, args.resume, device)
        opt.load_state_dict(ck["optimizer"])
        start_step, best_eval = int(ck.get("step", 0)), float(ck.get("best_eval", float("inf")))
    elif args.init_weights:
        load_expert_weights_(steer, args.init_weights, device)

    plan: list[tuple[int, list[int]]] = []  # (epoch, example indices) per optimizer step, deterministic from the seed
    for epoch in range(args.epochs):
        order = list(range(len(train_ds)))
        random.Random(args.seed + epoch).shuffle(order)
        plan += [(epoch, b) for b in token_budget_steps(train_ds, order, args.tokens_per_step)]
    total_steps = len(plan) if not args.max_steps else min(len(plan), start_step + args.max_steps)
    todo = plan[start_step:total_steps]

    def lr_at(s: int) -> float:
        if s < args.warmup_steps:
            return args.lr * (s + 1) / max(args.warmup_steps, 1)
        p = min(max((s - args.warmup_steps) / max(total_steps - args.warmup_steps, 1), 0.0), 1.0)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))

    def run_eval(step: int) -> float:
        if eval_ds is None:
            return float("nan")
        set_checkpointing(model, first, False)
        prev_track = steer.track_envelope
        steer.track_envelope = False
        tl, tn = 0.0, 0
        with torch.no_grad():
            for i in range(len(eval_ds)):
                ids_cpu, lbl_cpu, _, _ = eval_ds.get_item(i)
                ids = ids_cpu.to(device)
                lab = shifted_from_token_labels(lbl_cpu.to(device))
                h = forward_hidden(model, ids)
                l, n = CrossEntropy.evaluate(h, model.lm_head.weight, lab)
                tl, tn = tl + l, tn + n
        steer.track_envelope = prev_track
        v = tl / max(tn, 1)
        print(f"[sft4] EVAL step={step} loss={v:.4f} ppl={math.exp(min(v, 20)):.2f}", flush=True)
        return v

    log_path = out_dir / "sft_log.jsonl"
    step = start_step
    epoch = todo[0][0] if todo else args.epochs - 1
    if start_step == 0 and eval_ds is not None:
        best_eval = run_eval(0)
    t_run = time.perf_counter()
    for epoch, batch_indices in todo:
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        loss_sum, tok_sum, seq_tok = 0.0, 0, 0
        for idx in batch_indices:
            ids_cpu, lbl_cpu, slen, _ = train_ds.get_item(idx)
            ids = ids_cpu.to(device, non_blocking=True)
            lab = shifted_from_token_labels(lbl_cpu.to(device, non_blocking=True))
            if slen <= args.ckpt_above:
                set_checkpointing(model, first, False)
            elif slen <= args.ckpt_above + 1536:
                set_checkpointing(model, first, True, every=2)
            else:
                set_checkpointing(model, first, True, every=1)
            h = forward_hidden(model, ids)
            l, n = ce.backward(h, model.lm_head.weight, lab)
            loss_sum, tok_sum, seq_tok = loss_sum + l, tok_sum + n, seq_tok + slen
            del h, ids, lab
        for p in params:
            if p.grad is not None:
                p.grad.div_(max(tok_sum, 1))
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        steer.clamp_norms_()
        if args.max_mlp_ratio > 0.0:
            steer.project_envelope_()
        if (step + 1) % 25 == 0:
            steer.rebalance_()
        step += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        env_mean = steer.mean_envelope_ratio()
        env_layers = {str(k): round(v, 4) for k, v in sorted(steer._last_ratios.items())}
        rec = {"step": step, "epoch": epoch + 1, "loss": round(loss_sum / max(tok_sum, 1), 4), "lr": round(lr, 8),
               "grad_norm": round(gnorm, 4), "examples": len(batch_indices), "target_tok": tok_sum, "seq_tok": seq_tok,
               "tgt_tok_s": round(tok_sum / dt, 1), "seq_tok_s": round(seq_tok / dt, 1), "sec": round(dt, 2),
               "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "env_ratio": round(env_mean, 4), "env_layers": env_layers}
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        print(f"[sft4] step {step}/{total_steps} loss={rec['loss']:.4f} env={env_mean*100:.1f}% "
              f"{rec['seq_tok_s']:.0f} seq tok/s ({rec['tgt_tok_s']:.0f} tgt) {dt:.1f}s vram={rec['vram_gb']} GiB", flush=True)
        if args.eval_every and step % args.eval_every == 0:
            ev = run_eval(step)
            if not math.isnan(ev) and ev < best_eval:
                best_eval = ev
                save_checkpoint(out_dir / "steer_sft_best.pt", steer, opt, step, epoch + 1, best_eval, rec)
        if args.save_every and step % args.save_every == 0:
            ck = out_dir / f"steer_sft_step_{step:05d}.pt"
            save_checkpoint(ck, steer, opt, step, epoch + 1, best_eval, rec, keep_last_steps=args.keep_last_steps)
            background_copy([ck, out_dir / "steer_sft_best.pt", log_path], sync)
        if step >= total_steps:
            break

    final_ev = run_eval(step)
    save_checkpoint(out_dir / "steer_sft_final.pt", steer, opt, step, args.epochs, min(best_eval, final_ev),
                    {"final_eval": final_ev, "layers": list(layers), "ff": args.ff, "max_mlp_ratio": args.max_mlp_ratio})
    background_copy([out_dir / "steer_sft_final.pt", out_dir / "steer_sft_best.pt", log_path], sync)
    print(f"[sft4] DONE {step} steps in {(time.perf_counter() - t_run) / 60:.1f} min, final eval {final_ev:.4f}", flush=True)


if __name__ == "__main__":
    main()
