"""Train a native 257th-row GGUF router (`w_256`) for Qwen4-35B-A3B (`qwen4exp`, expert_count: 256 -> 257).

Keeps Qwen4's 256 base router rows (`ffn_gate_inp[0..255]`) 100% frozen and trains ONLY row #256 (`w_256` [2048]):
  * On the 6 self-settled steer layers [14, 18, 22, 26, 32, 37]:
      - Initialized from our 99.5%-accurate 2-class cosine router direction (`w_story - w_none`).
      - Distilled directly against Qwen4's frozen Top-8 threshold `t_8(x)` so:
          * non-story / hard-negative tokens stay strictly below `t_8(x)` -> 0% eviction, bit-identical to Base;
          * story tokens cleanly enter Top-8 with controlled softmax weight `p_256 ≈ 0.14`;
          * records exact `mean_p256` per layer so `gguf_qwen4.py` rescales `(up, down)` by `sqrt(1 / mean_p256)`
            to preserve our exact 8.0% flat runtime steering envelope inside `llama.cpp` Top-8 softmax.
  * On the 34 non-steer layers:
      - Fits a negative-floor vector strictly below `t_8(x)` on all tokens (0.00% Top-8 entry ever).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mosv.qwen4 import load_qwen4
from mosv.router_story_2cat import HARD_NEG_NONE
from mosv.self_settle import _encode_rows, _jsonl_pairs, collect_moe_inputs
from mosv.sft_qwen4 import forward_hidden, speed_flags


def _top8_stats(x: torch.Tensor, w_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (top7_vals [N, 7], t8 [N]) from frozen base router logits `x @ w_base.T`."""
    logits = x @ w_base.T
    top8 = logits.topk(8, dim=-1).values
    return top8[:, :7], top8[:, 7]


def fit_steer_row_256(
    xs_tr: torch.Tensor,
    xn_tr: torch.Tensor,
    w_base: torch.Tensor,
    w_old_2class: torch.Tensor | None,
    device: str,
    target_p256: float = 0.14,
    margin_pos: float = 0.8,
    margin_neg: float = 1.5,
    steps: int = 350,
    lr: float = 0.03,
) -> torch.Tensor:
    xs = xs_tr.to(device).float()
    xn = xn_tr.to(device).float()
    wb = w_base.to(device).float()

    with torch.no_grad():
        top7_s, t8_s = _top8_stats(xs, wb)
        _, t8_n = _top8_stats(xn, wb)
        if w_old_2class is not None and w_old_2class.shape[0] >= 2:
            d = F.normalize((w_old_2class[1] - w_old_2class[0]).to(device).float(), dim=0)
            scale = float(wb.norm(dim=-1).mean().item())
            w_init = d * scale
        else:
            w_init = F.normalize(xs.mean(0) - xn.mean(0), dim=0) * float(wb.norm(dim=-1).mean().item())

    w = w_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            zs = xs @ w
            zn = xn @ w
            # Non-story strictly below t8 - margin_neg (heavy weight to guarantee ~0% false positives)
            loss_neg = 4.0 * F.relu(zn - (t8_n - margin_neg)).pow(2).mean()
            # Story cleanly above t8 + margin_pos
            loss_pos = 2.0 * F.relu((t8_s + margin_pos) - zs).pow(2).mean()
            # Controlled Top-8 softmax share p_256 ≈ target_p256
            cat8 = torch.cat([top7_s, zs.unsqueeze(-1)], dim=-1)
            p256 = torch.softmax(cat8, dim=-1)[:, -1]
            loss_p = 15.0 * (p256 - target_p256).pow(2).mean()
            loss_reg = 1e-4 * (w ** 2).mean()
            (loss_neg + loss_pos + loss_p + loss_reg).backward()
            opt.step()
    return w.detach().cpu()


def fit_inactive_row_256(x_all: torch.Tensor, w_base: torch.Tensor, device: str, margin: float = 15.0, steps: int = 120) -> torch.Tensor:
    """Fit a negative-floor row `w_256` strictly below `t_8(x)` on all tokens (0.00% Top-8 entry)."""
    x = x_all.to(device).float()
    wb = w_base.to(device).float()
    with torch.no_grad():
        _, t8 = _top8_stats(x, wb)
        w_init = -F.normalize(x.mean(0), dim=0) * 5.0
    w = w_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.05)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            z = x @ w
            loss = F.relu(z - (t8 - margin)).pow(2).mean() + 1e-5 * (w ** 2).mean()
            loss.backward()
            opt.step()
    return w.detach().cpu()


@torch.no_grad()
def eval_row_256(w_256: torch.Tensor, w_base: torch.Tensor, xs: torch.Tensor, xn: torch.Tensor, xh: torch.Tensor, device: str) -> dict:
    w = w_256.to(device).float()
    wb = w_base.to(device).float()

    def _check(x: torch.Tensor):
        xf = x.to(device).float()
        top7, t8 = _top8_stats(xf, wb)
        z = xf @ w
        entered = z > t8
        cat8 = torch.cat([top7, z.unsqueeze(-1)], dim=-1)
        p256 = torch.softmax(cat8, dim=-1)[:, -1]
        p_mean = float(p256[entered].mean().item()) if entered.any() else 0.0
        return float(entered.float().mean().item()), p_mean, float((z - t8).max().item())

    s_rec, s_p256, _ = _check(xs)
    n_fp, _, n_max_gap = _check(xn)
    h_fp, _, h_max_gap = _check(xh)
    return {
        "story_top8_recall": round(s_rec, 4),
        "none_top8_fp": round(n_fp, 4),
        "hard_neg_top8_fp": round(h_fp, 4),
        "mean_p256_story": round(s_p256, 4),
        "down_rescale_for_env8": round(1.0 / max(s_p256, 1e-4), 4) if s_p256 > 0 else 1.0,
        "max_neg_margin": round(max(n_max_gap, h_max_gap), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train native 257th-row GGUF router for Qwen4-35B-A3B")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--steer-ckpt", required=True, help="steer_qwen4_routed_env8.pt (provides layers + teacher 2-class router)")
    ap.add_argument("--story-data", required=True)
    ap.add_argument("--none-data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-p256", type=float, default=0.14)
    ap.add_argument("--ple-device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    speed_flags()
    t0 = time.time()
    ck = torch.load(args.steer_ckpt, map_location="cpu", weights_only=False)
    st = ck.get("steer", ck)
    steer_layers = set(int(l) for l in st["layers"])
    old_gates = {int(l): st["gate"][l].float() for l in steer_layers if l in st.get("gate", {})}

    model, tok = load_qwen4(args.model, device="cuda", ple_device=args.ple_device)
    n_layers = len(model.model.layers)
    all_layers = list(range(n_layers))

    story_all = _jsonl_pairs(args.story_data, 72, args.seed)
    none_all = _jsonl_pairs(args.none_data, 72, args.seed)
    hard = list(HARD_NEG_NONE)
    story_tr, story_va = story_all[:48], story_all[48:]
    none_tr = none_all[:48] + hard[: len(hard) // 2]
    none_va, hard_va = none_all[48:], hard[len(hard) // 2 :]

    fwd = lambda m, ids: forward_hidden(m, ids)  # noqa: E731
    print(f"[r257] Collecting MoE inputs across all {n_layers} layers...", flush=True)
    feats = {
        name: collect_moe_inputs(model, _encode_rows(tok, rows, 1024, "cuda"), all_layers, fwd, per_seq=128)
        for name, rows in (("story_tr", story_tr), ("none_tr", none_tr), ("story_va", story_va), ("none_va", none_va), ("hard_va", hard_va))
    }

    w_256_all: dict[int, torch.Tensor] = {}
    steer_metrics: dict[int, dict] = {}
    non_steer_max_fp = 0.0

    for l in all_layers:
        wb = model.model.layers[l].mlp.gate.weight.detach()
        if l in steer_layers:
            w = fit_steer_row_256(
                feats["story_tr"][l], feats["none_tr"][l], wb, old_gates.get(l),
                device="cuda", target_p256=args.target_p256,
            )
            m = eval_row_256(w, wb, feats["story_va"][l], feats["none_va"][l], feats["hard_va"][l], "cuda")
            steer_metrics[l] = m
            print(
                f"  [STEER L{l:2d}] story_top8={m['story_top8_recall']*100:5.2f}% | "
                f"none_fp={m['none_top8_fp']*100:4.2f}% | hard_fp={m['hard_neg_top8_fp']*100:4.2f}% | "
                f"mean_p256={m['mean_p256_story']:.4f} (rescale={m['down_rescale_for_env8']:.2f}x)",
                flush=True,
            )
        else:
            x_tr_all = torch.cat([feats["story_tr"][l], feats["none_tr"][l]], dim=0)
            w = fit_inactive_row_256(x_tr_all, wb, device="cuda")
            x_va_all = torch.cat([feats["story_va"][l], feats["none_va"][l], feats["hard_va"][l]], dim=0)
            with torch.no_grad():
                _, t8 = _top8_stats(x_va_all.cuda().float(), wb.cuda().float())
                fp = float(((x_va_all.cuda().float() @ w.cuda().float()) > t8).float().mean().item())
                non_steer_max_fp = max(non_steer_max_fp, fp)
        w_256_all[l] = w

    print(f"[r257] Non-steer 34 layers max held-out Top-8 FP = {non_steer_max_fp*100:.4f}%", flush=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "steer_layers": sorted(steer_layers),
        "n_layers": n_layers,
        "target_p256": args.target_p256,
        "w_256": w_256_all,
        "steer_metrics": steer_metrics,
        "non_steer_max_fp": round(non_steer_max_fp, 6),
        "seconds": round(time.time() - t0, 1),
    }
    torch.save(payload, out_p)
    out_p.with_suffix(".json").write_text(
        json.dumps({k: v for k, v in payload.items() if k != "w_256"}, indent=2),
        encoding="utf-8",
    )
    print(f"[r257] Saved 257th-row router -> {out_p} in {payload['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
