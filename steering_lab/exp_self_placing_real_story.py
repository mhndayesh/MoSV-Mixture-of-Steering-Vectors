"""Non-Overfitting Real-Novel Proof of Self-Placing MoSV Experts (Qwen3-0.6B, Dual RX 9070 XT).

Uses 240 real published-novel training examples (prompts_v6_stage1.jsonl, 1 single epoch,
zero memorization!) and evaluates on 40 completely UNSEEN books (eval_v6_v7_long_horizon.jsonl).

Phase 1 (GPU 0, ~45s):
  Attach lightweight ff=64 SwiGLU experts + learnable per-layer gates g_l = sigmoid(alpha_l)
  across ALL 28 layers of Qwen3-0.6B. Train 1 epoch with L1 sparsity on g_l.
  Each layer's settled importance = g_l * ||down_l||_F.
  Automatically discovers:
    - auto_settled_1        (top-1 settled layer)
    - auto_settled_3_spaced (top-3 with min_gap=3)
    - auto_settled_3_raw    (top-3 raw, no spacing constraint)

Phase 2 (Parallel GPU 0 + GPU 1, ~2 min):
  Train identical 1-epoch MoSV experts (ff=128, lr=4e-4, bs=8, 30 steps = 1 exact epoch)
  at every placement and compare unseen-book held-out NLL/PPL + general-domain drift:
    GPU 0: auto_settled_1, auto_settled_3_spaced, auto_settled_3_raw, hardcoded_3 [7, 14, 21]
    GPU 1: early_3 [2, 5, 8], mid_3 [12, 15, 18], deep_3 [20, 23, 26], clps_1 [16]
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

REPO = Path(r"c:\projects\ll steering  playground\MoSV-Mixture-of-Steering-Vectors")
TRAIN_JSONL = REPO / "data_review" / "qwen4b" / "v6_novels" / "prompts_v6_stage1.jsonl"
VAL_JSONL = REPO / "data_review" / "qwen4b" / "v7_novels_round2" / "eval_v6_v7_long_horizon.jsonl"

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL = "Qwen/Qwen3-0.6B"
N_TRAIN = 240
N_VAL = 40
MAX_PROMPT_TOKS = 224
MAX_TARGET_TOKS = 256
BATCH_SIZE = 8
DISCOVERY_FF = 64
POLISH_FF = 128
LR = 4.0e-4
GATE_LR = 6.0e-2
L1_LAMBDA = 0.08


def load_novel_splits(tok):
    def read_split(path: Path, limit: int):
        rows = []
        seen_books = set()
        # First pass: maximize book diversity (1 per book), then fill remaining
        all_objs = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                all_objs.append(json.loads(line))
        ordered = []
        rest = []
        for obj in all_objs:
            bid = obj.get("book_id", "")
            if bid and bid not in seen_books:
                seen_books.add(bid)
                ordered.append(obj)
            else:
                rest.append(obj)
        ordered.extend(rest)

        for obj in ordered:
            if len(rows) >= limit:
                break
            p_txt = obj.get("prompt", "")
            t_txt = obj.get("reference", "")
            if not p_txt or not t_txt:
                continue
            p_str = tok.apply_chat_template(
                [{"role": "user", "content": p_txt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            p_ids = tok.encode(p_str, add_special_tokens=False)
            t_ids = tok.encode(t_txt, add_special_tokens=False)
            if len(t_ids) < 64:
                continue
            if len(p_ids) > MAX_PROMPT_TOKS:
                p_ids = p_ids[-MAX_PROMPT_TOKS:]
            t_ids = t_ids[:MAX_TARGET_TOKS]
            rows.append((p_ids + t_ids, len(p_ids)))
        return rows

    train_rows = read_split(TRAIN_JSONL, N_TRAIN)
    val_rows = read_split(VAL_JSONL, N_VAL)

    gen_rows = []
    for p, t in GENERAL_ANCHOR:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        t_ids = tok.encode(t, add_special_tokens=False)
        gen_rows.append((p_ids + t_ids, len(p_ids)))
    return train_rows, val_rows, gen_rows


def eval_nll(model, rows) -> tuple[float, int]:
    import torch
    import torch.nn.functional as F
    loss_sum, tok_sum = 0.0, 0
    with torch.no_grad():
        for ids, plen in rows:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            loss_sum += float(F.cross_entropy(logits, inp[0, plen:], reduction="sum").item())
            tok_sum += len(ids) - plen
    return loss_sum / max(tok_sum, 1), tok_sum


def run_discovery_worker(vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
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
    train_rows, val_rows, gen_rows = load_novel_splits(tok)
    base_val, val_toks = eval_nll(model, val_rows)
    base_gen, _ = eval_nll(model, gen_rows)
    print(f"[DISCOVERY] Loaded {len(train_rows)} train / {len(val_rows)} unseen-book val ({val_toks} tok) | Base val_nll={base_val:.4f} (ppl={math.exp(base_val):.2f})", flush=True)

    torch.manual_seed(42)
    alpha = torch.zeros(n_layers, device="cuda:0", requires_grad=True)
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
                x = inputs[0]
                g_w, u_w, d_w = experts[i]
                gate_val = torch.sigmoid(alpha[i]).to(x.dtype)
                h = F.silu(x @ g_w.to(x.dtype).T) * (x @ u_w.to(x.dtype).T)
                return output + gate_val * (h @ d_w.to(x.dtype).T)
            return hook
        hooks.append(model.model.layers[li].mlp.register_forward_hook(mk(li)))

    opt = torch.optim.AdamW([
        {"params": params, "lr": LR * 2.0, "weight_decay": 0.01},
        {"params": [alpha], "lr": GATE_LR, "weight_decay": 0.0},
    ])

    steps = len(train_rows) // BATCH_SIZE
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        gates = torch.sigmoid(alpha)
        l1_w = L1_LAMBDA * min(1.0, (step + 1) / 8.0)
        for b in range(BATCH_SIZE):
            ids, plen = train_rows[step * BATCH_SIZE + b]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean") / BATCH_SIZE
            loss.backward()
        (l1_w * gates.mean()).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    with torch.no_grad():
        final_gates = torch.sigmoid(alpha).cpu().tolist()
        eff_scores = [final_gates[li] * float(experts[li][2].detach().float().norm().item()) for li in range(n_layers)]

    for h in hooks:
        h.remove()

    top1 = select_diverse_layers(eff_scores, k=1, min_gap=3)
    top3_spaced = select_diverse_layers(eff_scores, k=3, min_gap=3)
    top3_raw = sorted(sorted(range(n_layers), key=lambda i: eff_scores[i], reverse=True)[:3])

    out = {
        "base_val_nll": round(base_val, 4),
        "base_val_ppl": round(math.exp(base_val), 3),
        "base_gen_nll": round(base_gen, 4),
        "val_tokens": val_toks,
        "discovery_seconds": round(time.time() - t0, 1),
        "settled_top1": top1,
        "settled_top3_spaced": top3_spaced,
        "settled_top3_raw": top3_raw,
        "layer_gates": [round(g, 4) for g in final_gates],
        "layer_eff_scores": [round(s, 4) for s in eff_scores],
    }
    (OUT / "exp_sp_real_discovery.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DISCOVERY] Done in {out['discovery_seconds']}s | top1={top1} | top3_spaced={top3_spaced} | top3_raw={top3_raw}", flush=True)


def run_polish_worker(worker_id: int, vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mosv.experts_qwen3 import Steer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    disc = json.loads((OUT / "exp_sp_real_discovery.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)

    train_rows, val_rows, gen_rows = load_novel_splits(tok)
    width = model.config.hidden_size
    steps = len(train_rows) // BATCH_SIZE

    if worker_id == 0:
        placements = [
            ("auto_settled_1", tuple(disc["settled_top1"])),
            ("auto_settled_3_spaced", tuple(disc["settled_top3_spaced"])),
            ("auto_settled_3_raw", tuple(disc["settled_top3_raw"])),
            ("hardcoded_3_L7_14_21", (7, 14, 21)),
        ]
    else:
        placements = [
            ("early_3_L2_5_8", (2, 5, 8)),
            ("mid_3_L12_15_18", (12, 15, 18)),
            ("deep_3_L20_23_26", (20, 23, 26)),
            ("clps_1_L16", (16,)),
        ]

    runs = {}
    for pname, layers in placements:
        p_t0 = time.time()
        torch.manual_seed(42)
        steer = Steer(
            classes=["none", "story"],
            width=width,
            device="cuda:0",
            ff=POLISH_FF,
            seed=42,
            layers=layers,
            force_expert=1,
        )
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

        v_nll, _ = eval_nll(model, val_rows)
        g_nll, _ = eval_nll(model, gen_rows)
        drop = disc["base_val_nll"] - v_nll
        drift = g_nll - disc["base_gen_nll"]

        for h in steer.hooks:
            h.remove()
        del steer, opt
        torch.cuda.empty_cache()

        runs[pname] = {
            "layers": list(layers),
            "val_nll": round(v_nll, 4),
            "val_ppl": round(math.exp(v_nll), 3),
            "val_nll_drop": round(drop, 4),
            "gen_nll_drift": round(drift, 4),
            "seconds": round(time.time() - p_t0, 1),
        }
        print(
            f"[GPU{worker_id}] {pname:<24} {str(list(layers)):<14} | val_nll={v_nll:.4f} "
            f"(drop={drop:+.4f}, ppl={math.exp(v_nll):.2f}) | gen_drift={drift:+.4f} ({time.time()-p_t0:.1f}s)",
            flush=True,
        )

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    (OUT / f"exp_sp_real_gpu{worker_id}.json").write_text(json.dumps({"worker": worker_id, "peak_vram_gib": peak_vram, "runs": runs}, indent=2), encoding="utf-8")
    print(f"[GPU{worker_id}] DONE in {time.time()-t0:.1f}s, peak VRAM={peak_vram} GiB", flush=True)


def run_supervisor() -> None:
    t0 = time.time()
    script = str(Path(__file__).resolve())
    py = sys.executable
    job = OwnedJob()
    try:
        print("=== Phase 1: Real-Novel Self-Placing Discovery (GPU 0, 240 novels, 1 epoch) ===", flush=True)
        pd = subprocess.Popen([py, script, "--mode", "discover", "--vram-cap", "13.6"], env=gpu_env(0))
        job.assign(pd)
        if pd.wait() != 0:
            raise SystemExit("Discovery failed")

        print("\n=== Phase 2: Parallel 1-Epoch Unseen-Book Comparison (GPU 0 + GPU 1) ===", flush=True)
        p0 = subprocess.Popen([py, script, "--mode", "polish", "--worker", "0", "--vram-cap", "13.6"], env=gpu_env(0))
        p1 = subprocess.Popen([py, script, "--mode", "polish", "--worker", "1", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Polish failed: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    disc = json.loads((OUT / "exp_sp_real_discovery.json").read_text(encoding="utf-8"))
    w0 = json.loads((OUT / "exp_sp_real_gpu0.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT / "exp_sp_real_gpu1.json").read_text(encoding="utf-8"))
    all_runs = {**w0["runs"], **w1["runs"]}
    merged = {
        "experiment": "exp_self_placing_real_novels_qwen3_06b",
        "model": MODEL,
        "total_wall_seconds": round(time.time() - t0, 1),
        "gpu0_peak_vram_gib": w0["peak_vram_gib"],
        "gpu1_peak_vram_gib": w1["peak_vram_gib"],
        "discovery": disc,
        "runs": all_runs,
    }
    out_path = OUT / "exp_self_placing_real_novels_qwen3_06b.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"REAL-NOVEL SELF-PLACING PROOF COMPLETE in {merged['total_wall_seconds']}s "
          f"(Base Unseen-Book NLL={disc['base_val_nll']}, PPL={disc['base_val_ppl']})")
    print("=" * 92)
    print(f"{'Placement':<26} {'Layers':<14} {'Unseen NLL':<11} {'NLL Drop':<10} {'Unseen PPL':<11} {'Gen Drift'}")
    print("-" * 92)
    for k, r in sorted(all_runs.items(), key=lambda kv: kv[1]["val_nll"]):
        print(f"{k:<26} {str(r['layers']):<14} {r['val_nll']:<11.4f} {r['val_nll_drop']:+<10.4f} {r['val_ppl']:<11.2f} {r['gen_nll_drift']:+.4f}")
    print(f"\nSaved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervisor", "discover", "polish"], default="supervisor")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.mode == "supervisor":
        run_supervisor()
    elif args.mode == "discover":
        run_discovery_worker(args.vram_cap)
    else:
        run_polish_worker(args.worker, args.vram_cap)


if __name__ == "__main__":
    main()
