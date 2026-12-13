"""72-Run Long-Context Self-Settling Scaling Matrix (Qwen3-0.6B, Dual RX 9070 XT).

Tests TWO core research questions simultaneously on real long-context novel chapters:
  1. Long-Context vs Short-Context Settling:
       Do experts settle onto DIFFERENT layers when discovered on 2,048-token full chapters
       vs 512-token short snippets?
  2. Depth (K=3..6 layers) x Width (ff per layer) x Placement (72 controlled runs):
       - K in {3, 4, 5, 6} expert layers
       - 6 Width Tiers:
           * fixed_512 : ff=512 per layer (same per-layer width as SFT-v3)
           * fixed_256 : ff=256 per layer
           * iso_1536  : total_ff ~ 1536 (3x512, 4x384, 5x308, 6x256) -- exact SFT-v3 budget!
           * iso_768   : total_ff ~ 768  (3x256, 4x192, 5x154, 6x128)
           * iso_384   : total_ff ~ 384  (3x128, 4x96,  5x77,  6x64)
           * iso_192   : total_ff ~ 192  (3x64,  4x48,  5x38,  6x32)
       - 3 Placements:
           * long_settled  (discovered on 2,048-token real chapters)
           * short_settled (discovered on 512-token snippets)
           * uniform       (evenly spaced hardcoded baseline)

4 K x 6 width tiers x 3 placements = 72 exact controlled long-context training runs,
evaluated on 24 completely unseen long-context novel chapters (up to 2,048 tokens each).
Runs in parallel across GPU 0 (36 runs) and GPU 1 (36 runs) under Windows OwnedJob
with strict WDDM VRAM caps (<= 13.6 / 13.2 GiB) and incremental disk saves.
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
from exp_clps_layer_scout import OwnedJob, gpu_env, select_diverse_layers

REPO = Path(r"c:\projects\ll steering  playground\MoSV-Mixture-of-Steering-Vectors")
STAGE1_JSONL = REPO / "data_review" / "qwen4b" / "v6_novels" / "prompts_v6_stage1.jsonl"
STAGE2_JSONL = REPO / "data_review" / "qwen4b" / "v6_novels" / "prompts_v6_stage2.jsonl"
VAL_JSONL = REPO / "data_review" / "qwen4b" / "v7_novels_round2" / "eval_v6_v7_long_horizon.jsonl"

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL = "Qwen/Qwen3-0.6B"
N_LONG_TRAIN = 120   # 120 real full chapters (up to 2,048 tokens each, 1 exact epoch, bs=8 -> 15 steps)
N_LONG_VAL = 24      # 24 unseen long-horizon novel chapters (up to 2,048 tokens each)
N_SHORT_DISC = 160   # 160 short 512-token snippets for short-context discovery comparison
BATCH_SIZE = 8
LR = 4.0e-4

# 6 Width tiers x 4 K values = 24 (K, tier) combos x 3 placements = 72 runs!
WIDTH_TIERS = {
    "fixed_512": {3: 512, 4: 512, 5: 512, 6: 512},
    "fixed_256": {3: 256, 4: 256, 5: 256, 6: 256},
    "iso_1536":  {3: 512, 4: 384, 5: 308, 6: 256},
    "iso_768":   {3: 256, 4: 192, 5: 154, 6: 128},
    "iso_384":   {3: 128, 4: 96,  5: 77,  6: 64},
    "iso_192":   {3: 64,  4: 48,  5: 38,  6: 32},
}


def load_chapter_rows(tok, path: Path, limit: int, max_p: int, max_t: int, min_t: int = 128):
    """Load book-diverse (prompt_ids + target_ids, prompt_len) tuples."""
    all_objs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            all_objs.append(json.loads(line))
    seen_books = set()
    ordered, rest = [], []
    for obj in all_objs:
        bid = obj.get("book_id", "")
        if bid and bid not in seen_books:
            seen_books.add(bid)
            ordered.append(obj)
        else:
            rest.append(obj)
    ordered.extend(rest)

    rows = []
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
        if len(t_ids) < min_t:
            continue
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        t_ids = t_ids[:max_t]
        rows.append((p_ids + t_ids, len(p_ids)))
    return rows


def uniform_layers(n_layers: int, k: int) -> list[int]:
    """Evenly spaced K layers inside [1..n_layers-2]."""
    return [int(round((i + 1) * n_layers / (k + 1))) for i in range(k)]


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
            del inp, logits
    return loss_sum / max(tok_sum, 1), tok_sum


def run_discovery_worker(mode: str, vram_cap_gib: float) -> None:
    """Phase 1: mode='short' (GPU 0, 512 tok) or mode='long' (GPU 1, 2048 tok chapters)."""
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
    # Enable gradient checkpointing during 2048-tok discovery so all 28 layers stay < 4 GiB VRAM!
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    width = model.config.hidden_size

    if mode == "short":
        rows = load_chapter_rows(tok, STAGE1_JSONL, N_SHORT_DISC, max_p=224, max_t=256, min_t=64)
    else:
        rows = load_chapter_rows(tok, STAGE2_JSONL, N_LONG_TRAIN, max_p=512, max_t=1536, min_t=512)

    avg_len = float(np.mean([len(r[0]) for r in rows]))
    print(f"[DISC:{mode.upper()}] Loaded {len(rows)} examples (avg_len={avg_len:.0f} tok)", flush=True)

    torch.manual_seed(42)
    disc_ff = 64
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
        {"params": params, "lr": 8.0e-4, "weight_decay": 0.01},
        {"params": [alpha], "lr": 0.08, "weight_decay": 0.0},
    ])

    steps = len(rows) // BATCH_SIZE
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        gates = torch.sigmoid(alpha)
        l1_w = 0.08 * min(1.0, (step + 1) / 5.0)
        for b in range(BATCH_SIZE):
            ids, plen = rows[step * BATCH_SIZE + b]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean") / BATCH_SIZE
            loss.backward()
            del inp, logits, loss
        (l1_w * gates.mean()).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.empty_cache()

    with torch.no_grad():
        final_gates = torch.sigmoid(alpha).cpu().tolist()
        eff_scores = [final_gates[li] * float(experts[li][2].detach().float().norm().item()) for li in range(n_layers)]

    for h in hooks:
        h.remove()

    # Pick top-K layers for K=3, 4, 5, 6 with min_gap=3 (min_gap=2 for K=6 if needed)
    picked = {}
    for k in [3, 4, 5, 6]:
        gap = 3 if k <= 5 else 2
        picked[str(k)] = select_diverse_layers(eff_scores, k=k, min_gap=gap)

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out = {
        "mode": mode,
        "n_examples": len(rows),
        "avg_tokens": round(avg_len, 1),
        "seconds": round(time.time() - t0, 1),
        "peak_vram_gib": peak_vram,
        "picked_layers": picked,
        "layer_gates": [round(g, 4) for g in final_gates],
        "layer_eff_scores": [round(s, 4) for s in eff_scores],
    }
    (OUT / f"exp_scale72_disc_{mode}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DISC:{mode.upper()}] DONE in {out['seconds']}s (VRAM={peak_vram} GiB) | picked={picked}", flush=True)


def run_matrix_worker(worker_id: int, vram_cap_gib: float) -> None:
    """Phase 2: run 36 of the 72 controlled long-context training jobs on this GPU."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mosv.experts_qwen3 import Steer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    disc_short = json.loads((OUT / "exp_scale72_disc_short.json").read_text(encoding="utf-8"))
    disc_long = json.loads((OUT / "exp_scale72_disc_long.json").read_text(encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    width = model.config.hidden_size

    train_rows = load_chapter_rows(tok, STAGE2_JSONL, N_LONG_TRAIN, max_p=512, max_t=1536, min_t=512)
    val_rows = load_chapter_rows(tok, VAL_JSONL, N_LONG_VAL, max_p=512, max_t=1536, min_t=512)
    base_val_nll, val_toks = eval_nll(model, val_rows)
    print(f"[GPU{worker_id}] Loaded {len(train_rows)} long train / {len(val_rows)} unseen long val ({val_toks} tok) | Base NLL={base_val_nll:.4f} (PPL={math.exp(base_val_nll):.2f})", flush=True)

    # Build the exact 72-job schedule deterministically
    all_jobs = []
    for tier_name, k_map in WIDTH_TIERS.items():
        for k in [3, 4, 5, 6]:
            ff = k_map[k]
            for place_mode in ["long_settled", "short_settled", "uniform"]:
                if place_mode == "long_settled":
                    layers = disc_long["picked_layers"][str(k)]
                elif place_mode == "short_settled":
                    layers = disc_short["picked_layers"][str(k)]
                else:
                    layers = uniform_layers(n_layers, k)
                all_jobs.append({
                    "id": f"{tier_name}_K{k}_ff{ff}_{place_mode}",
                    "tier": tier_name,
                    "K": k,
                    "ff": ff,
                    "total_ff": k * ff,
                    "placement": place_mode,
                    "layers": layers,
                })

    # Split 72 jobs evenly: even indices -> GPU 0 (36 jobs), odd indices -> GPU 1 (36 jobs)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % 2 == worker_id]
    steps = len(train_rows) // BATCH_SIZE
    out_file = OUT / f"exp_scale72_gpu{worker_id}.json"

    results = []
    for ji, job in enumerate(my_jobs, 1):
        j_t0 = time.time()
        layers = tuple(job["layers"])
        ff = job["ff"]
        torch.manual_seed(42)

        steer = Steer(
            classes=["none", "story"],
            width=width,
            device="cuda:0",
            ff=ff,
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
                del inp, logits, loss
            torch.nn.utils.clip_grad_norm_(steer.parameters(), 1.0)
            opt.step()
            steer.clamp_norms_()

        val_nll, _ = eval_nll(model, val_rows)
        drop = base_val_nll - val_nll

        for h in steer.hooks:
            h.remove()
        del steer, opt
        torch.cuda.empty_cache()

        rec = {
            **job,
            "val_nll": round(val_nll, 4),
            "val_ppl": round(math.exp(val_nll), 3),
            "val_nll_drop": round(drop, 4),
            "seconds": round(time.time() - j_t0, 1),
        }
        results.append(rec)
        print(
            f"[GPU{worker_id}] ({ji:2d}/{len(my_jobs)}) {job['id']:<38} {str(list(layers)):<22} | "
            f"PPL={rec['val_ppl']:.2f} (drop={drop:+.4f}) [{rec['seconds']}s]",
            flush=True,
        )
        # Incremental write after every run
        out_file.write_text(json.dumps({
            "worker": worker_id,
            "base_val_nll": round(base_val_nll, 4),
            "base_val_ppl": round(math.exp(base_val_nll), 3),
            "val_tokens": val_toks,
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
            "completed": len(results),
            "results": results,
        }, indent=2), encoding="utf-8")

    print(f"[GPU{worker_id}] ALL {len(results)} RUNS DONE in {time.time()-t0:.1f}s", flush=True)


def run_supervisor() -> None:
    t0 = time.time()
    script = str(Path(__file__).resolve())
    py = sys.executable
    job = OwnedJob()
    try:
        print("=== Phase 1: Short (512 tok, GPU 0) vs Long Chapter (2048 tok, GPU 1) Discovery ===", flush=True)
        p_s = subprocess.Popen([py, script, "--mode", "disc_short", "--vram-cap", "13.6"], env=gpu_env(0))
        p_l = subprocess.Popen([py, script, "--mode", "disc_long", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p_s)
        job.assign(p_l)
        rc_s, rc_l = p_s.wait(), p_l.wait()
        if rc_s != 0 or rc_l != 0:
            raise SystemExit(f"Discovery failed: short={rc_s}, long={rc_l}")

        print("\n=== Phase 2: 72-Run Long-Context Scaling Matrix (36 GPU 0 + 36 GPU 1) ===", flush=True)
        p0 = subprocess.Popen([py, script, "--mode", "matrix", "--worker", "0", "--vram-cap", "13.6"], env=gpu_env(0))
        p1 = subprocess.Popen([py, script, "--mode", "matrix", "--worker", "1", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Matrix failed: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    ds = json.loads((OUT / "exp_scale72_disc_short.json").read_text(encoding="utf-8"))
    dl = json.loads((OUT / "exp_scale72_disc_long.json").read_text(encoding="utf-8"))
    w0 = json.loads((OUT / "exp_scale72_gpu0.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT / "exp_scale72_gpu1.json").read_text(encoding="utf-8"))
    all_runs = sorted(w0["results"] + w1["results"], key=lambda r: r["val_nll"])

    merged = {
        "experiment": "exp_scaling_72_matrix_qwen3_06b",
        "model": MODEL,
        "total_wall_seconds": round(time.time() - t0, 1),
        "base_val_nll": w0["base_val_nll"],
        "base_val_ppl": w0["base_val_ppl"],
        "gpu0_peak_vram_gib": w0["peak_vram_gib"],
        "gpu1_peak_vram_gib": w1["peak_vram_gib"],
        "discovery_short_512": ds,
        "discovery_long_2048": dl,
        "runs": all_runs,
    }
    out_path = OUT / "exp_scaling_72_matrix_qwen3_06b.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"72-RUN LONG-CONTEXT SCALING MATRIX COMPLETE in {merged['total_wall_seconds']}s "
          f"(Base Unseen Long-Chapter PPL={merged['base_val_ppl']}, VRAM={merged['gpu0_peak_vram_gib']}/{merged['gpu1_peak_vram_gib']} GiB)")
    print("=" * 96)
    print(f"Short (512 tok) settled layers : {ds['picked_layers']}")
    print(f"Long (2048 tok) settled layers : {dl['picked_layers']}")

    print("\n--- TOP 10 OF ALL 72 RUNS ---")
    for r in all_runs[:10]:
        print(f"  {r['id']:<40} {str(r['layers']):<22} | PPL={r['val_ppl']:.2f} (drop={r['val_nll_drop']:+.4f}) total_ff={r['total_ff']}")

    print("\n--- MEAN NLL DROP BY PLACEMENT (across all 24 K x ff combos) ---")
    for pm in ["long_settled", "short_settled", "uniform"]:
        sub = [r["val_nll_drop"] for r in all_runs if r["placement"] == pm]
        print(f"  {pm:<15}: mean_drop={np.mean(sub):+.4f}  best_drop={max(sub):+.4f}")

    print("\n--- ISO-PARAMETER SCALING (exact same total params as K grows 3 -> 6, long_settled) ---")
    for tier in ["iso_1536", "iso_768", "iso_384", "iso_192", "fixed_512", "fixed_256"]:
        parts = []
        for k in [3, 4, 5, 6]:
            r = next(x for x in all_runs if x["tier"] == tier and x["K"] == k and x["placement"] == "long_settled")
            parts.append(f"K={k}(ff={r['ff']}):{r['val_ppl']:.2f}")
        print(f"  {tier:<10} | " + "  |  ".join(parts))
    print(f"\nSaved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervisor", "disc_short", "disc_long", "matrix"], default="supervisor")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.mode == "supervisor":
        run_supervisor()
    elif args.mode == "disc_short":
        run_discovery_worker("short", args.vram_cap)
    elif args.mode == "disc_long":
        run_discovery_worker("long", args.vram_cap)
    else:
        run_matrix_worker(args.worker, args.vram_cap)


if __name__ == "__main__":
    main()
