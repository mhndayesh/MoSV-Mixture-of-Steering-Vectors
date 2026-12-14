"""CLPS v2 Cross-Model Atlas — Testing whether optimal expert layers are universal or model-specific.

Runs CLPS v2 (with calibrated KL penalty 1 / (1 + 50 * D) to reject final-layer logit traps)
across 4 distinct cached models and 4 distinct skills (Story, Code, Math, JSON/Structured):
  GPU 0: Qwen/Qwen3-0.6B (28 layers) + Qwen3-4B-Base (36 layers)
  GPU 1: Qwen/Qwen2.5-Coder-3B-Instruct (36 layers) + Qwen/Qwen3.5-2B

Reuses the exact same General Anchor + Story/Code/Math data from exp_clps_layer_scout.py
plus a 4th domain: Structured JSON extraction (format/schema skill).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from exp_clps_layer_scout import (
    CAUSAL_C,
    DOMAIN_DATA,
    GENERAL_ANCHOR,
    OwnedJob,
    compute_routability,
    gpu_env,
    select_diverse_layers,
)

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

# Add 4th domain: Structured JSON / Schema extraction (format-following skill)
JSON_DOMAIN = [
    ("Extract name, role, and years_exp as JSON: 'Elena Vasquez is a Senior Robotics Engineer with 9 years of experience.'",
     '{"name": "Elena Vasquez", "role": "Senior Robotics Engineer", "years_exp": 9}'),
    ("Extract city, temp_c, and condition as JSON: 'In Reykjavik today it is 4 degrees Celsius with light sleet.'",
     '{"city": "Reykjavik", "temp_c": 4, "condition": "light sleet"}'),
    ("Extract product, price_usd, and in_stock as JSON: 'The Titanium Camping Mug costs $28.50 and is currently available.'",
     '{"product": "Titanium Camping Mug", "price_usd": 28.5, "in_stock": true}'),
    ("Extract author, year, and genre as JSON: 'Dune was published in 1965 by Frank Herbert as a science fiction novel.'",
     '{"author": "Frank Herbert", "year": 1965, "genre": "science fiction"}'),
    ("Extract flight, origin, destination as JSON: 'Flight LH402 departs Frankfurt at noon bound for Newark.'",
     '{"flight": "LH402", "origin": "Frankfurt", "destination": "Newark"}'),
    ("Extract server, status, cpu_pct as JSON: 'Node prod-db-03 is degraded with CPU utilization at 94 percent.'",
     '{"server": "prod-db-03", "status": "degraded", "cpu_pct": 94}'),
    ("Extract drug, dose_mg, frequency as JSON: 'Prescribe Amoxicillin 500 mg taken three times daily.'",
     '{"drug": "Amoxicillin", "dose_mg": 500, "frequency": "three times daily"}'),
    ("Extract ticker, change_pct, volume_m as JSON: 'NVDA rose 3.4% today on 48.2 million shares traded.'",
     '{"ticker": "NVDA", "change_pct": 3.4, "volume_m": 48.2}'),
    ("Extract event, date, attendees as JSON: 'The Q3 Design Review is scheduled for 2026-10-14 with 18 attendees.'",
     '{"event": "Q3 Design Review", "date": "2026-10-14", "attendees": 18}'),
    ("Extract language, framework, port as JSON: 'The Rust service uses Axum and listens on port 8080.'",
     '{"language": "Rust", "framework": "Axum", "port": 8080}'),
    ("Extract team_home, team_away, score as JSON: 'Arsenal defeated Chelsea 2-1 at the Emirates.'",
     '{"team_home": "Arsenal", "team_away": "Chelsea", "score": "2-1"}'),
    ("Extract book_id, pages, hardcover as JSON: 'Catalog item BK-991 has 412 pages in paperback edition.'",
     '{"book_id": "BK-991", "pages": 412, "hardcover": false}'),
]

ALL_DOMAINS = {**DOMAIN_DATA, "json": JSON_DOMAIN}

GPU0_MODELS = [
    {"id": "qwen3_0.6b", "path": "Qwen/Qwen3-0.6B", "is_base": False},
    {"id": "qwen3_4b_base", "path": r"C:\llm\models\qwen3-4b-base\hf", "is_base": True},
]

GPU1_MODELS = [
    {"id": "qwen25_coder_3b", "path": "Qwen/Qwen2.5-Coder-3B-Instruct", "is_base": False},
    {"id": "qwen35_2b", "path": "Qwen/Qwen3.5-2B", "is_base": False},
]


def get_layers_module(model):
    """Support standard CausalLM (model.model.layers) and hybrid/multimodal wrappers."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        return model.language_model.model.layers
    raise RuntimeError(f"Cannot locate transformer layers on {type(model)}")


def encode_pair_flex(tok, prompt: str, target: str, is_base: bool) -> tuple[list[int], int]:
    if is_base or not getattr(tok, "chat_template", None):
        p_str = f"User: {prompt}\nAssistant: "
    else:
        try:
            p_str = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            p_str = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
    p_ids = tok.encode(p_str, add_special_tokens=False)
    t_ids = tok.encode(target, add_special_tokens=False)
    return p_ids + t_ids, len(p_ids)


def scan_model(model_cfg: dict, worker_id: int) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m_t0 = time.time()
    mid = model_cfg["id"]
    mpath = model_cfg["path"]
    is_base = model_cfg["is_base"]
    print(f"\n[GPU{worker_id}] Loading {mid} ({mpath})...", flush=True)

    tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)

    layers_mod = get_layers_module(model)
    n_layers = len(layers_mod)
    print(f"[GPU{worker_id}] Loaded {mid} ({n_layers} layers) in {time.time()-m_t0:.1f}s", flush=True)

    def collect_stats(pairs):
        x_means = {l: [] for l in range(n_layers)}
        mu_vals = {l: [] for l in range(n_layers)}
        grads = {l: [] for l in range(n_layers)}
        for prompt, target in pairs:
            ids, plen = encode_pair_flex(tok, prompt, target, is_base)
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            t_slice = slice(plen, len(ids))
            deltas = {}
            hooks = []
            for li in range(n_layers):
                def mk(i):
                    def hook(_mod, inputs, output):
                        h_out = output[0] if isinstance(output, tuple) else output
                        x_in = inputs[0]
                        x_means[i].append(x_in[0, t_slice, :].detach().float().mean(dim=0).cpu())
                        mu_vals[i].append(float(h_out[0, t_slice, :].detach().float().norm(dim=-1).mean().item()))
                        d = torch.zeros_like(h_out, requires_grad=True)
                        deltas[i] = d
                        if isinstance(output, tuple):
                            return (h_out + d,) + tuple(output[1:])
                        return h_out + d
                    return hook
                hooks.append(layers_mod[li].mlp.register_forward_hook(mk(li)))

            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0, plen - 1:-1, :].float()
            loss = F.cross_entropy(logits, inp[0, plen:], reduction="mean")
            loss.backward()
            for h in hooks:
                h.remove()
            for li in range(n_layers):
                g = -deltas[li].grad[0, t_slice, :].detach().float()
                grads[li].append(g.mean(dim=0).cpu())
            del deltas, out, logits, loss, inp
        torch.cuda.empty_cache()
        return {
            "x_means": {l: torch.stack(x_means[l]) for l in range(n_layers)},
            "mu": {l: float(np.mean(mu_vals[l])) for l in range(n_layers)},
            "grads": {l: torch.stack(grads[l]) for l in range(n_layers)},
        }

    gen_stats = collect_stats(GENERAL_ANCHOR)
    gen_enc = [encode_pair_flex(tok, p, t, is_base) for p, t in GENERAL_ANCHOR[:6]]
    with torch.no_grad():
        base_gen_probs = []
        for ids, plen in gen_enc:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            base_gen_probs.append(F.log_softmax(logits, dim=-1).cpu())

    dom_results = {}
    for dom_name, dom_pairs in ALL_DOMAINS.items():
        d_t0 = time.time()
        dom_stats = collect_stats(dom_pairs)

        g_perp_unit = {}
        per_layer = []
        for li in range(n_layers):
            R, acc, split_cos = compute_routability(dom_stats["x_means"][li], gen_stats["x_means"][li])
            g_dom = dom_stats["grads"][li].mean(0)
            g_gen = gen_stats["grads"][li].mean(0)
            g_gen_hat = g_gen / g_gen.norm().clamp(min=1e-8)
            g_perp = g_dom - torch.dot(g_dom, g_gen_hat) * g_gen_hat
            mu_l = dom_stats["mu"][li]
            G_perp = mu_l * float(g_perp.norm().item())
            g_perp_unit[li] = g_perp / g_perp.norm().clamp(min=1e-8)
            per_layer.append({
                "layer": li,
                "depth_pct": round(100.0 * li / (n_layers - 1), 1),
                "mu_l": round(mu_l, 2),
                "routability_R": R,
                "router_acc": acc,
                "split_cos": split_cos,
                "G_perp": round(G_perp, 5),
            })

        # Causal NLL drop & General KL across all layers
        dom_enc = [encode_pair_flex(tok, p, t, is_base) for p, t in dom_pairs[:6]]
        with torch.no_grad():
            base_dom_sum, dom_toks = 0.0, 0
            for ids, plen in dom_enc:
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
                base_dom_sum += float(F.cross_entropy(logits, inp[0, plen:], reduction="sum").item())
                dom_toks += len(ids) - plen
            base_dom_nll = base_dom_sum / max(dom_toks, 1)

            c_drop, kl_dmg = {}, {}
            for li in range(n_layers):
                delta = (CAUSAL_C * dom_stats["mu"][li]) * g_perp_unit[li].to("cuda:0", dtype=torch.bfloat16)

                def hook(_m, _inp, output, _d=delta):
                    h_out = output[0] if isinstance(output, tuple) else output
                    h2 = h_out + _d.to(h_out.dtype)
                    return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2

                h = layers_mod[li].mlp.register_forward_hook(hook)

                d_sum = 0.0
                for ids, plen in dom_enc:
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
                    d_sum += float(F.cross_entropy(logits, inp[0, plen:], reduction="sum").item())
                c_drop[li] = base_dom_nll - (d_sum / max(dom_toks, 1))

                kl_sum, g_toks = 0.0, 0
                for (ids, plen), lp_b_cpu in zip(gen_enc, base_gen_probs):
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
                    lp_new = F.log_softmax(logits, dim=-1)
                    lp_b = lp_b_cpu.to("cuda:0")
                    kl = (lp_b.exp() * (lp_b - lp_new)).sum(dim=-1)
                    kl_sum += float(kl.sum().item())
                    g_toks += int(kl.numel())
                kl_dmg[li] = kl_sum / max(g_toks, 1)
                h.remove()

        # CLPS v2: stronger KL collateral damage penalty 1 / (1 + 50 * D)
        max_G = max(r["G_perp"] for r in per_layer) or 1e-8
        max_C = max(max(0.0, c_drop[l]) for l in range(n_layers)) or 1e-8
        clps_list = []
        for li, row in enumerate(per_layer):
            g_norm = row["G_perp"] / max_G
            c_norm = max(0.0, c_drop[li]) / max_C
            clps_v2 = row["routability_R"] * g_norm * c_norm / (1.0 + 50.0 * kl_dmg[li])
            row["causal_nll_drop_C"] = round(c_drop[li], 5)
            row["collateral_kl_D"] = round(kl_dmg[li], 5)
            row["clps_v2"] = round(clps_v2, 4)
            clps_list.append(clps_v2)

        min_gap = max(3, n_layers // 9)
        top1 = select_diverse_layers(clps_list, k=1, min_gap=min_gap)
        top3 = select_diverse_layers(clps_list, k=3, min_gap=min_gap)
        top1_pct = round(100.0 * top1[0] / (n_layers - 1), 1)
        top3_pct = [round(100.0 * x / (n_layers - 1), 1) for x in top3]
        dom_results[dom_name] = {
            "seconds": round(time.time() - d_t0, 1),
            "best1_layer": top1[0],
            "best1_depth_pct": top1_pct,
            "best3_layers": top3,
            "best3_depth_pct": top3_pct,
            "layers": per_layer,
        }
        print(
            f"[GPU{worker_id}] {mid:<16} | {dom_name:<5} | best1=L{top1[0]:2d} ({top1_pct:4.1f}%) | "
            f"best3={top3} ({top3_pct}) | {dom_results[dom_name]['seconds']}s",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {"model_id": mid, "n_layers": n_layers, "domains": dom_results}


def run_worker(worker_id: int, vram_cap_gib: float) -> None:
    import torch
    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    models = GPU0_MODELS if worker_id == 0 else GPU1_MODELS
    out = {}
    for mcfg in models:
        try:
            out[mcfg["id"]] = scan_model(mcfg, worker_id)
        except Exception as exc:
            print(f"[GPU{worker_id}] ERROR on {mcfg['id']}: {exc}", flush=True)
            out[mcfg["id"]] = {"error": str(exc)}

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out_file = OUT / f"exp_clps_cross_gpu{worker_id}.json"
    out_file.write_text(json.dumps({"worker": worker_id, "peak_vram_gib": peak_vram, "models": out}, indent=2), encoding="utf-8")
    print(f"[GPU{worker_id}] ALL DONE in {time.time()-t0:.1f}s, peak VRAM={peak_vram} GiB", flush=True)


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
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Worker failure: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    w0 = json.loads((OUT / "exp_clps_cross_gpu0.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT / "exp_clps_cross_gpu1.json").read_text(encoding="utf-8"))
    merged = {
        "experiment": "exp_clps_v2_cross_model_atlas",
        "total_wall_seconds": round(time.time() - t0, 1),
        "gpu0_peak_vram_gib": w0["peak_vram_gib"],
        "gpu1_peak_vram_gib": w1["peak_vram_gib"],
        "models": {**w0["models"], **w1["models"]},
    }
    out_path = OUT / "exp_clps_v2_cross_model_atlas.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"CROSS-MODEL CLPS v2 ATLAS COMPLETE in {merged['total_wall_seconds']}s "
          f"(VRAM GPU0={merged['gpu0_peak_vram_gib']} GiB, GPU1={merged['gpu1_peak_vram_gib']} GiB)")
    print("=" * 92)
    print(f"{'Model':<18} {'Layers':<7} {'Story Best1':<15} {'Code Best1':<15} {'Math Best1':<15} {'JSON Best1'}")
    print("-" * 92)
    for mid, mdata in merged["models"].items():
        if "error" in mdata:
            print(f"{mid:<18} ERROR: {mdata['error']}")
            continue
        cells = []
        for dom in ["story", "code", "math", "json"]:
            d = mdata["domains"][dom]
            cells.append(f"L{d['best1_layer']:2d} ({d['best1_depth_pct']:4.1f}%)")
        print(f"{mid:<18} {mdata['n_layers']:<7} {cells[0]:<15} {cells[1]:<15} {cells[2]:<15} {cells[3]}")
    print(f"\nSaved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.worker < 0:
        run_supervisor()
    else:
        run_worker(args.worker, args.vram_cap)


if __name__ == "__main__":
    main()
