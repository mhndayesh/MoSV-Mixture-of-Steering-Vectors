"""End-to-End Router + Self-Placing Verification (0.6B on GPU 0) & Qwen3-4B Discovery (GPU 1).

Answers two critical questions before touching production MoSV training:
  1. GPU 0 (Qwen3-0.6B):
     - Measures real 2-class (none vs story) linear router accuracy across ALL 28 layers,
       including hard-negative non-fiction traps ("Jira user story", "chapter summary",
       "character encoding") from mosv/router_story_2cat.py.
     - Checks whether L1 in unconstrained auto-settled [1, 17, 26] breaks routing!
     - Compares LIVE ROUTED performance (router active, force_expert=None!) of:
         (a) unconstrained auto-settled [1, 17, 26]
         (b) routability-gated auto-settled (only layers with router_acc >= 0.90 & hard_neg >= 0.85)
         (c) hardcoded [7, 14, 21]
  2. GPU 1 (Qwen3-4B-Instruct-2507):
     - Runs fast Phase-1 Self-Placing Discovery (ff=32 across all 36 layers, 96 real novels)
       + per-layer router accuracy (including hard negatives) on Qwen3-4B!
     - Shows whether Qwen3-4B Story wants layers far from (9, 18, 27) or close enough
       that SFT-v3 does NOT need a 7.7h retrain right now.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, r"c:\projects\ll steering  playground\MoSV-Mixture-of-Steering-Vectors")
from exp_clps_layer_scout import GENERAL_ANCHOR, OwnedJob, gpu_env, select_diverse_layers
from exp_self_placing_real_story import (
    BATCH_SIZE,
    GATE_LR,
    L1_LAMBDA,
    LR,
    MAX_PROMPT_TOKS,
    MAX_TARGET_TOKS,
    POLISH_FF,
    TRAIN_JSONL,
    VAL_JSONL,
    eval_nll,
    load_novel_splits,
)
from mosv.router_story_2cat import HARD_NEG_NONE

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL_06B = "Qwen/Qwen3-0.6B"
MODEL_4B = r"C:\llm\models\qwen3-4b-steer\hf"


def encode_qa_list(tok, pairs: list[tuple[str, str]], max_p: int = 224, max_t: int = 256):
    out = []
    for p, t in pairs:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)[-max_p:]
        t_ids = tok.encode(t, add_special_tokens=False)[:max_t]
        out.append((p_ids + t_ids, len(p_ids)))
    return out


def fit_and_eval_routers_all_layers(model, story_tr, none_tr, story_val, none_val, hard_neg_val, n_layers: int):
    """Fit unit-norm logistic/centroid 2-class router (none vs story) at every layer 0..N-1."""
    import torch
    import torch.nn.functional as F

    def collect_x(rows):
        per_l = {l: [] for l in range(n_layers)}
        hooks = []
        for li in range(n_layers):
            def mk(i):
                def hook(_m, inputs, _out):
                    per_l[i].append(inputs[0][0].detach().float().cpu())
                return hook
            hooks.append(model.model.layers[li].mlp.register_forward_hook(mk(li)))
        with torch.no_grad():
            for ids, plen in rows:
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                _ = model(input_ids=inp, use_cache=False)
                # Keep only answer/target tokens [plen:]
                for li in range(n_layers):
                    per_l[li][-1] = per_l[li][-1][plen:]
        for h in hooks:
            h.remove()
        return {l: torch.cat(per_l[l], dim=0) for l in range(n_layers)}  # [total_toks, D]

    x_st_tr = collect_x(story_tr)
    x_no_tr = collect_x(none_tr)
    x_st_va = collect_x(story_val)
    x_no_va = collect_x(none_val)
    x_hn_va = collect_x(hard_neg_val)

    router_weights = {}
    metrics = []
    for li in range(n_layers):
        # Fit ridge-regularized unit-norm linear gate ON GPU (~5ms/layer instead of slow CPU!)
        xs = F.normalize(x_st_tr[li].to("cuda:0"), dim=-1)
        xn = F.normalize(x_no_tr[li].to("cuda:0"), dim=-1)
        w = torch.stack([F.normalize(xn.mean(0), dim=0), F.normalize(xs.mean(0), dim=0)], dim=0).clone().requires_grad_(True)
        X = torch.cat([xn, xs], dim=0)
        y = torch.cat([torch.zeros(xn.shape[0], dtype=torch.long, device="cuda:0"), torch.ones(xs.shape[0], dtype=torch.long, device="cuda:0")])
        opt = torch.optim.Adam([w], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            loss = F.cross_entropy(X @ w.T * 10.0, y) + 1e-3 * (w ** 2).mean()
            loss.backward()
            opt.step()
        w_fin = w.detach()
        router_weights[li] = w_fin.cpu()

        # Evaluate token-level accuracy on unseen story, unseen general none, and HARD-NEGATIVE none
        with torch.no_grad():
            st_acc = float(((F.normalize(x_st_va[li].to("cuda:0"), dim=-1) @ w_fin.T).argmax(-1) == 1).float().mean().item())
            no_acc = float(((F.normalize(x_no_va[li].to("cuda:0"), dim=-1) @ w_fin.T).argmax(-1) == 0).float().mean().item())
            hn_acc = float(((F.normalize(x_hn_va[li].to("cuda:0"), dim=-1) @ w_fin.T).argmax(-1) == 0).float().mean().item())
        del xs, xn, X, y, w, w_fin, opt
        metrics.append({
            "layer": li,
            "story_acc": round(st_acc, 4),
            "none_acc": round(no_acc, 4),
            "hard_neg_acc": round(hn_acc, 4),
            "min_acc": round(min(st_acc, no_acc, hn_acc), 4),
        })
    torch.cuda.empty_cache()
    return router_weights, metrics


def run_gpu0_routed_06b(vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mosv.experts_qwen3 import Steer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL_06B, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_06B, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    width = model.config.hidden_size
    train_rows, val_rows, gen_rows = load_novel_splits(tok)
    hn_rows = encode_qa_list(tok, HARD_NEG_NONE)

    # Fit & audit 2-class router at ALL 28 layers
    print(f"[GPU0 0.6B] Fitting & auditing 2-class router across all {n_layers} layers...", flush=True)
    router_w, r_metrics = fit_and_eval_routers_all_layers(
        model,
        story_tr=train_rows[:24],
        none_tr=gen_rows[:8] + hn_rows[:4],
        story_val=val_rows[:16],
        none_val=gen_rows[8:],
        hard_neg_val=hn_rows[4:],
        n_layers=n_layers,
    )
    for m in r_metrics:
        if m["layer"] in [0, 1, 2, 4, 7, 10, 14, 17, 21, 26, 27]:
            print(f"  [0.6B Router L{m['layer']:2d}] story={m['story_acc']:.3f} none={m['none_acc']:.3f} hard_neg={m['hard_neg_acc']:.3f}", flush=True)

    # Load previous Phase-1 discovery scores on 0.6B
    disc = json.loads((OUT / "exp_sp_real_discovery.json").read_text(encoding="utf-8"))
    eff_scores = disc["layer_eff_scores"]

    # Routability-gated auto-settled: only allow layers with min_acc >= 0.85 AND layer >= 4
    gated_scores = [
        eff_scores[li] if (li >= 4 and r_metrics[li]["min_acc"] >= 0.85) else 0.0
        for li in range(n_layers)
    ]
    gated_top3 = select_diverse_layers(gated_scores, k=3, min_gap=3)
    print(f"[GPU0 0.6B] Routability-gated auto-settled top-3 = {gated_top3} (vs unconstrained [1, 17, 26])", flush=True)

    base_val, _ = eval_nll(model, val_rows)
    base_hn, _ = eval_nll(model, hn_rows)

    # Train & evaluate LIVE ROUTED (force_expert=None!) experts for 3 placements
    placements = [
        ("unconstrained_auto_1_17_26", (1, 17, 26)),
        ("routed_gated_auto", tuple(gated_top3)),
        ("hardcoded_7_14_21", (7, 14, 21)),
    ]
    steps = len(train_rows) // BATCH_SIZE
    routed_runs = {}
    for pname, layers in placements:
        p_t0 = time.time()
        torch.manual_seed(42)
        steer = Steer(classes=["none", "story"], width=width, device="cuda:0", ff=POLISH_FF, seed=42, layers=layers, force_expert=1)
        steer.attach(model)
        opt = torch.optim.AdamW(steer.parameters(), lr=LR, weight_decay=0.01)
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            for b in range(BATCH_SIZE):
                ids, plen = train_rows[step * BATCH_SIZE + b]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
                loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean") / BATCH_SIZE
                loss.backward()
            torch.nn.utils.clip_grad_norm_(steer.parameters(), 1.0)
            opt.step()
            steer.clamp_norms_()

        # Now install the trained linear router weights & turn LIVE ROUTING ON (force_expert=None)!
        with torch.no_grad():
            for li in layers:
                steer.gate[li].copy_(router_w[li].to("cuda:0"))
        steer.force_expert = None
        for c in steer.routed.values():
            c.zero_()

        routed_val, _ = eval_nll(model, val_rows)
        val_route_share = steer.routed_share()
        routed_hn, _ = eval_nll(model, hn_rows)
        hn_route_share = steer.routed_share()

        for h in steer.hooks:
            h.remove()
        del steer, opt
        torch.cuda.empty_cache()

        routed_runs[pname] = {
            "layers": list(layers),
            "routed_val_nll": round(routed_val, 4),
            "routed_val_ppl": round(math.exp(routed_val), 3),
            "routed_val_drop": round(base_val - routed_val, 4),
            "routed_hn_drift": round(routed_hn - base_hn, 4),
            "story_route_pct": {str(l): round(100 * val_route_share[l]["story"], 1) for l in layers},
            "hard_neg_none_pct": {str(l): round(100 * hn_route_share[l]["none"], 1) for l in layers},
            "seconds": round(time.time() - p_t0, 1),
        }
        print(
            f"[GPU0 LIVE-ROUTED] {pname:<26} {str(list(layers)):<12} | "
            f"unseen_ppl={math.exp(routed_val):.2f} (drop={base_val - routed_val:+.4f}) | "
            f"hn_drift={routed_hn - base_hn:+.4f} | hn_none%={routed_runs[pname]['hard_neg_none_pct']}",
            flush=True,
        )

    out = {
        "model": MODEL_06B,
        "base_val_nll": round(base_val, 4),
        "base_val_ppl": round(math.exp(base_val), 3),
        "base_hn_nll": round(base_hn, 4),
        "router_per_layer": r_metrics,
        "gated_top3": gated_top3,
        "routed_runs": routed_runs,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "exp_routed_self_placing_06b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[GPU0] DONE in {out['seconds']}s, peak VRAM={out['peak_vram_gib']} GiB", flush=True)


def run_gpu1_4b_discovery(vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL_4B, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_4B, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    width = model.config.hidden_size
    print(f"[GPU1 4B] Loaded Qwen3-4B ({n_layers} layers) in {time.time()-t0:.1f}s", flush=True)

    train_rows, val_rows, gen_rows = load_novel_splits(tok)
    hn_rows = encode_qa_list(tok, HARD_NEG_NONE)
    # Use 96 diverse real novels (12 steps x bs=8) for fast ~90s discovery on 4B
    train_4b = train_rows[:96]

    # 1. Per-layer router accuracy on Qwen3-4B
    print(f"[GPU1 4B] Auditing 2-class router across all {n_layers} layers...", flush=True)
    _, r_metrics = fit_and_eval_routers_all_layers(
        model,
        story_tr=train_4b[:24],
        none_tr=gen_rows[:8] + hn_rows[:4],
        story_val=val_rows[:12],
        none_val=gen_rows[8:],
        hard_neg_val=hn_rows[4:],
        n_layers=n_layers,
    )

    # 2. Phase-1 Self-Placing Discovery across ALL 36 layers (ff=32 -> ~1.1 GiB extra VRAM!)
    print(f"[GPU1 4B] Running Phase-1 Self-Placing Discovery across all {n_layers} layers (96 novels)...", flush=True)
    d_t0 = time.time()
    torch.manual_seed(42)
    disc_ff = 32
    alpha = torch.zeros(n_layers, device="cuda:0", requires_grad=True)
    experts = {}
    params = []
    for li in range(n_layers):
        g_w = (torch.randn(disc_ff, width, device="cuda:0") * 0.02).requires_grad_()
        u_w = (torch.randn(disc_ff, width, device="cuda:0") * 0.02).requires_grad_()
        d_w = (torch.randn(width, disc_ff, device="cuda:0") * 0.005).requires_grad_()
        experts[li] = (g_w, u_w, d_w)
        params.extend([g_w, u_w, d_w])

    hooks = []
    for li in range(n_layers):
        def mk(i):
            def hook(_mod, inputs, output):
                x = inputs[0]
                g_w, u_w, d_w = experts[i]
                gate_val = torch.sigmoid(alpha[i]).to(x.dtype)
                h = F.silu(x @ g_w.to(x.dtype).T) * (x @ u_w.to(x.dtype).T)
                return output + gate_val * (h @ d_w.to(x.dtype).T)
            return hook
        hooks.append(model.model.layers[li].mlp.register_forward_hook(mk(li)))

    opt = torch.optim.AdamW([
        {"params": params, "lr": 6.0e-4, "weight_decay": 0.01},
        {"params": [alpha], "lr": 0.08, "weight_decay": 0.0},
    ])
    steps = len(train_4b) // BATCH_SIZE
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        gates = torch.sigmoid(alpha)
        l1_w = 0.08 * min(1.0, (step + 1) / 4.0)
        for b in range(BATCH_SIZE):
            ids, plen = train_4b[step * BATCH_SIZE + b]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean") / BATCH_SIZE
            loss.backward()
        (l1_w * gates.mean()).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.empty_cache()

    with torch.no_grad():
        final_gates = torch.sigmoid(alpha).cpu().tolist()
        eff_scores = [final_gates[li] * float(experts[li][2].detach().float().norm().item()) for li in range(n_layers)]

    for h in hooks:
        h.remove()

    top3_unconstrained = select_diverse_layers(eff_scores, k=3, min_gap=4)
    gated_scores = [eff_scores[li] if (li >= 5 and r_metrics[li]["min_acc"] >= 0.85) else 0.0 for li in range(n_layers)]
    top3_routed = select_diverse_layers(gated_scores, k=3, min_gap=4)

    # Compare current SFT-v3 layers (9, 18, 27) rank in eff_scores
    ranked = sorted(range(n_layers), key=lambda i: eff_scores[i], reverse=True)
    ranks_9_18_27 = {str(l): ranked.index(l) + 1 for l in [9, 18, 27]}

    out = {
        "model": MODEL_4B,
        "n_layers": n_layers,
        "discovery_seconds": round(time.time() - d_t0, 1),
        "top3_unconstrained": top3_unconstrained,
        "top3_routed_safe": top3_routed,
        "current_sft_v3_ranks_out_of_36": ranks_9_18_27,
        "top10_layers": [{"layer": i, "eff": round(eff_scores[i], 4), "gate": round(final_gates[i], 4), **r_metrics[i]} for i in ranked[:10]],
        "sft_v3_layers_detail": [{"layer": i, "eff": round(eff_scores[i], 4), "gate": round(final_gates[i], 4), **r_metrics[i]} for i in [9, 18, 27]],
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "total_seconds": round(time.time() - t0, 1),
    }
    (OUT / "exp_4b_self_placing_discovery.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[GPU1 4B] DONE in {out['total_seconds']}s (VRAM={out['peak_vram_gib']} GiB) | "
          f"unconstrained={top3_unconstrained} | routed_safe={top3_routed} | ranks(9,18,27)={ranks_9_18_27}", flush=True)


def run_supervisor() -> None:
    t0 = time.time()
    script = str(Path(__file__).resolve())
    py = sys.executable
    job = OwnedJob()
    try:
        p0 = subprocess.Popen([py, script, "--worker", "0", "--vram-cap", "13.6"], env=gpu_env(0))
        p1 = subprocess.Popen([py, script, "--worker", "1", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Worker failure: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    r0 = json.loads((OUT / "exp_routed_self_placing_06b.json").read_text(encoding="utf-8"))
    r1 = json.loads((OUT / "exp_4b_self_placing_discovery.json").read_text(encoding="utf-8"))
    print("\n" + "=" * 92)
    print(f"ROUTED SELF-PLACING (0.6B) + QWEN3-4B DISCOVERY COMPLETE in {round(time.time()-t0, 1)}s")
    print("=" * 92)
    print(f"\n--- Qwen3-0.6B LIVE ROUTED RESULTS (Base PPL={r0['base_val_ppl']}) ---")
    for k, v in r0["routed_runs"].items():
        print(f"  {k:<26} {str(v['layers']):<12} | PPL={v['routed_val_ppl']:.2f} (drop={v['routed_val_drop']:+.4f}) | hn_drift={v['routed_hn_drift']:+.4f} | story%={v['story_route_pct']} | hn_none%={v['hard_neg_none_pct']}")
    print(f"\n--- Qwen3-4B SELF-PLACING DISCOVERY ---")
    print(f"  Unconstrained Top-3 : {r1['top3_unconstrained']}")
    print(f"  Routed-Safe Top-3   : {r1['top3_routed_safe']}")
    print(f"  Current SFT-v3 (9,18,27) ranks out of 36: {r1['current_sft_v3_ranks_out_of_36']}")
    for row in r1["sft_v3_layers_detail"]:
        print(f"    L{row['layer']:2d}: eff={row['eff']:.4f} gate={row['gate']:.3f} | story_acc={row['story_acc']:.3f} hard_neg={row['hard_neg_acc']:.3f}")
    print("  Top-5 discovered on Qwen3-4B:")
    for row in r1["top10_layers"][:5]:
        print(f"    L{row['layer']:2d}: eff={row['eff']:.4f} gate={row['gate']:.3f} | story_acc={row['story_acc']:.3f} hard_neg={row['hard_neg_acc']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.worker == 0:
        run_gpu0_routed_06b(args.vram_cap)
    elif args.worker == 1:
        run_gpu1_4b_discovery(args.vram_cap)
    else:
        run_supervisor()


if __name__ == "__main__":
    main()
