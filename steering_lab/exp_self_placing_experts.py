"""Self-Placing MoSV Experts — Letting Each Expert Settle Into Its Own Layers During Training.

No hand-coded layer numbers! Every expert starts with a lightweight learnable
layer gate g_l = sigmoid(alpha_l) across ALL layers (0..N-1) and trains in 2 phases:

  Phase 1 (Discovery — 50 steps, all 28 layers open with L1 sparsity on g_l):
      h_l <- mlp_l(x) + g_l * expert_l(x)
      Loss = L_LM + lambda_l1 * mean(g_l)
      Layers that genuinely lower domain loss fight the L1 penalty and stay open;
      redundant/weak layers shrink toward 0.

  Phase 2 (Auto-Prune & Polish — 45 steps, ff=128 on top-K settled layers):
      Automatically selects the top-3 settled layers (with min_gap=3 so they don't
      collapse onto 3 adjacent layers) and trains a clean MoSV Steer expert there —
      comparing directly against:
        - hardcoded_3 [7, 14, 21]  (standard 25%/50%/75% MoSV)
        - clps_best1  [16]         (CLPS zero-training prediction)
        - early_1     [4]          (too early)
        - deep_1      [25]         (too deep)
        - auto_settled_3           (what the expert chose for itself!)

Runs Story (GPU 0) and Code (GPU 1) in parallel on Qwen3-0.6B (~2 min total).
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
from exp_clps_layer_scout import DOMAIN_DATA, GENERAL_ANCHOR, OwnedJob, gpu_env, select_diverse_layers
from exp_clps_training_proof import HELD_OUT, encode_pairs, eval_nll

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL = "Qwen/Qwen3-0.6B"
DISCOVERY_FF = 64
DISCOVERY_STEPS = 55
DISCOVERY_LR = 2.0e-3
GATE_LR = 8.0e-2
L1_LAMBDA = 0.15

POLISH_FF = 128
POLISH_STEPS = 45
POLISH_LR = 1.5e-3


def run_discovery(model, train_enc, n_layers: int, width: int):
    """Phase 1: attach learnable sparse layer gates across ALL layers and let the expert settle."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(42)
    # Learnable gate logits (init 0.0 -> sigmoid = 0.5)
    alpha = torch.zeros(n_layers, device="cuda:0", requires_grad=True)
    # Lightweight SwiGLU adapter at every layer (down init to small nonzero so gate gets immediate gradient!)
    experts = {}
    params = []
    for li in range(n_layers):
        g_w = (torch.randn(DISCOVERY_FF, width, device="cuda:0") * 0.02).requires_grad_()
        u_w = (torch.randn(DISCOVERY_FF, width, device="cuda:0") * 0.02).requires_grad_()
        d_w = (torch.randn(width, DISCOVERY_FF, device="cuda:0") * 0.005).requires_grad_()
        experts[li] = (g_w, u_w, d_w)
        params.extend([g_w, u_w, d_w])

    hooks = []
    for li in range(n_layers):
        def mk(i):
            def hook(_mod, inputs, output):
                x = inputs[0]  # [1, T, D]
                g_w, u_w, d_w = experts[i]
                gate_val = torch.sigmoid(alpha[i]).to(x.dtype)
                h = F.silu(x @ g_w.to(x.dtype).T) * (x @ u_w.to(x.dtype).T)
                extra = h @ d_w.to(x.dtype).T
                return output + gate_val * extra
            return hook
        hooks.append(model.model.layers[li].mlp.register_forward_hook(mk(li)))

    opt = torch.optim.AdamW([
        {"params": params, "lr": DISCOVERY_LR, "weight_decay": 0.01},
        {"params": [alpha], "lr": GATE_LR, "weight_decay": 0.0},
    ])

    for step in range(DISCOVERY_STEPS):
        opt.zero_grad(set_to_none=True)
        gates = torch.sigmoid(alpha)
        # Warm up L1 sparsity over first 10 steps so adapters learn direction before pruning starts
        l1_w = L1_LAMBDA * min(1.0, (step + 1) / 10.0)
        for b in range(4):
            ids, plen = train_enc[(step * 4 + b) % len(train_enc)]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            lm_loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean") / 4.0
            lm_loss.backward()
        # Add L1 sparsity gradient directly on gates
        sparse_loss = l1_w * gates.mean()
        sparse_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    # Final settled importance per layer = gate_l * ||down_l||_F (true effective contribution!)
    with torch.no_grad():
        final_gates = torch.sigmoid(alpha).cpu().tolist()
        eff_scores = []
        for li in range(n_layers):
            d_norm = float(experts[li][2].detach().float().norm().item())
            eff_scores.append(final_gates[li] * d_norm)

    for h in hooks:
        h.remove()
    del experts, params, alpha, opt
    torch.cuda.empty_cache()

    return final_gates, eff_scores


def train_and_eval_placement(model, train_enc, val_enc, gen_enc, domain: str, layers: tuple[int, ...]):
    import torch
    import torch.nn.functional as F
    from mosv.experts_qwen3 import Steer

    width = model.config.hidden_size
    torch.manual_seed(42)
    steer = Steer(
        classes=["none", domain],
        width=width,
        device="cuda:0",
        ff=POLISH_FF,
        seed=42,
        layers=layers,
        force_expert=1,
    )
    steer.attach(model)
    opt = torch.optim.AdamW(steer.parameters(), lr=POLISH_LR, weight_decay=0.01)

    for step in range(POLISH_STEPS):
        opt.zero_grad(set_to_none=True)
        for b in range(4):
            ids, plen = train_enc[(step * 4 + b) % len(train_enc)]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean") / 4.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(steer.parameters(), 1.0)
        opt.step()
        steer.clamp_norms_()

    val_nll = eval_nll(model, val_enc)
    gen_nll = eval_nll(model, gen_enc)
    for h in steer.hooks:
        h.remove()
    del steer, opt
    torch.cuda.empty_cache()
    return val_nll, gen_nll


def run_worker(domain: str, vram_cap_gib: float) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    width = model.config.hidden_size
    train_enc = encode_pairs(tok, DOMAIN_DATA[domain])
    val_enc = encode_pairs(tok, HELD_OUT[domain])
    gen_enc = encode_pairs(tok, GENERAL_ANCHOR[:6])

    base_val = eval_nll(model, val_enc)
    base_gen = eval_nll(model, gen_enc)
    print(f"[{domain.upper()}] Base val_nll={base_val:.4f} (ppl={math.exp(base_val):.2f})", flush=True)

    # Phase 1: Self-placing discovery across all 28 layers
    d_t0 = time.time()
    gates, eff_scores = run_discovery(model, train_enc, n_layers, width)
    settled_top1 = select_diverse_layers(eff_scores, k=1, min_gap=3)
    settled_top3 = select_diverse_layers(eff_scores, k=3, min_gap=3)
    print(
        f"[{domain.upper()}] Phase 1 Discovery done in {time.time()-d_t0:.1f}s | "
        f"auto-settled top1={settled_top1} | auto-settled top3={settled_top3}",
        flush=True,
    )

    # Phase 2: Head-to-head training comparison
    placements = [
        ("early_1_L4", (4,)),
        ("deep_1_L25", (25,)),
        ("clps_best1_L16", (16,)),
        (f"auto_settled_1_L{settled_top1[0]}", tuple(settled_top1)),
        ("hardcoded_3_L7_14_21", (7, 14, 21)),
        ("clps_best3_L13_16_19", (13, 16, 19)),
        (f"auto_settled_3_{'_'.join(map(str, settled_top3))}", tuple(settled_top3)),
    ]

    runs = {}
    for pname, layers in placements:
        p_t0 = time.time()
        v_nll, g_nll = train_and_eval_placement(model, train_enc, val_enc, gen_enc, domain, layers)
        runs[pname] = {
            "layers": list(layers),
            "val_nll": round(v_nll, 4),
            "val_ppl": round(math.exp(v_nll), 3),
            "val_nll_drop": round(base_val - v_nll, 4),
            "gen_nll_drift": round(g_nll - base_gen, 4),
            "seconds": round(time.time() - p_t0, 1),
        }
        print(
            f"[{domain.upper()}] {pname:<26} | val_nll={v_nll:.4f} (drop={base_val - v_nll:+.4f}, ppl={math.exp(v_nll):.2f}) | "
            f"gen_drift={g_nll - base_gen:+.4f} ({time.time()-p_t0:.1f}s)",
            flush=True,
        )

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out = {
        "domain": domain,
        "base_val_nll": round(base_val, 4),
        "base_val_ppl": round(math.exp(base_val), 3),
        "base_gen_nll": round(base_gen, 4),
        "settled_top1": settled_top1,
        "settled_top3": settled_top3,
        "layer_gates": [round(g, 4) for g in gates],
        "layer_eff_scores": [round(s, 4) for s in eff_scores],
        "runs": runs,
        "peak_vram_gib": peak_vram,
        "total_seconds": round(time.time() - t0, 1),
    }
    (OUT / f"exp_self_placing_{domain}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{domain.upper()}] ALL DONE in {out['total_seconds']}s, peak VRAM={peak_vram} GiB", flush=True)


def run_supervisor() -> None:
    t0 = time.time()
    script = str(Path(__file__).resolve())
    py = sys.executable
    job = OwnedJob()
    try:
        p0 = subprocess.Popen([py, script, "--domain", "story", "--vram-cap", "13.6"], env=gpu_env(0))
        p1 = subprocess.Popen([py, script, "--domain", "code", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Worker failure: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    r_story = json.loads((OUT / "exp_self_placing_story.json").read_text(encoding="utf-8"))
    r_code = json.loads((OUT / "exp_self_placing_code.json").read_text(encoding="utf-8"))
    merged = {
        "experiment": "exp_self_placing_experts_qwen3_06b",
        "model": MODEL,
        "total_wall_seconds": round(time.time() - t0, 1),
        "story": r_story,
        "code": r_code,
    }
    out_path = OUT / "exp_self_placing_experts_qwen3_06b.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"SELF-PLACING EXPERTS + CLPS TRAINING PROOF COMPLETE in {merged['total_wall_seconds']}s")
    print("=" * 90)
    for dom, rd in [("STORY", r_story), ("CODE", r_code)]:
        print(f"\n=== {dom} | Auto-Settled Top-1: {rd['settled_top1']} | Top-3: {rd['settled_top3']} | Base PPL={rd['base_val_ppl']} ===")
        print(f"{'Placement':<28} {'Layers':<14} {'Val NLL':<9} {'NLL Drop':<10} {'Val PPL':<9} {'Gen Drift'}")
        print("-" * 90)
        for pname, r in rd["runs"].items():
            print(f"{pname:<28} {str(r['layers']):<14} {r['val_nll']:<9.4f} {r['val_nll_drop']:+<10.4f} {r['val_ppl']:<9.2f} {r['gen_nll_drift']:+.4f}")
    print(f"\nSaved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["supervisor", "story", "code"], default="supervisor")
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.domain == "supervisor":
        run_supervisor()
    else:
        run_worker(args.domain, args.vram_cap)


if __name__ == "__main__":
    main()
