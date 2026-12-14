"""Colab G4 probe: does the NVFP4 + Qwen4 training stack work on this GPU, and how fast is it? Writes a JSON report.

    python colab/probe_g4.py --stage env,kernels            # ~2 min, no model download
    python colab/probe_g4.py --stage e2e --model RadixArk/Qwen4-35B-A3B-NVFP4   # downloads ~44 GB, ~10 min

kernels: NVFP4 Triton W4A16 grouped GEMM vs the torch reference (forward + input-gradient correctness) and its speed vs
         bf16 baselines at the real Qwen4 expert shapes; fused CE (Liger / CCE / chunked) at vocab 248,320.
e2e:     real checkpoint load, VRAM, a language-modelling sanity loss on plain English, then MoSV forward+backward timing
         at 2K / 8K / 16K / 26K tokens (checkpointing off/on) and the top CUDA kernels of one 8K step (shows whether the
         Gated-DeltaNet layers run fla Triton kernels or the slow torch fallback).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPORT: dict = {}


def timed(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def stage_env():
    import psutil

    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)), "arch_list": torch.cuda.get_arch_list(),
            "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
            "host_ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
            "disk_free_gib": round(shutil.disk_usage("/content" if Path("/content").exists() else ".").free / 2**30, 1)}
    for m in ("triton", "transformers", "fla", "liger_kernel", "cut_cross_entropy", "kernels", "causal_conv1d"):
        try:
            info[m] = getattr(importlib.import_module(m), "__version__", "ok")
        except Exception as e:  # noqa: BLE001
            info[m] = f"MISSING {type(e).__name__}"
    x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    dt = timed(lambda: x @ x)
    info["bf16_matmul_tflops"] = round(2 * 8192 ** 3 / dt / 1e12, 1)
    REPORT["env"] = info
    print(json.dumps(info, indent=1), flush=True)


def make_experts(E=256, H=2048, I=512, impl="triton", seed=0):
    from mosv.nvfp4 import NVFP4Experts, quantize_nvfp4

    torch.manual_seed(seed)
    ex = NVFP4Experts(E, H, I, device="cuda", impl=impl)
    for e in range(E):
        for proj, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            p, s, s2 = quantize_nvfp4(torch.randn(*shape, device="cuda") * 0.02)
            ex.load_expert(e, proj, p, s, s2)
    return ex


def stage_kernels():
    from mosv.nvfp4 import HAVE_TRITON

    out = {"have_triton": HAVE_TRITON}
    E, H, I, K = 256, 2048, 512, 8
    ex = make_experts(E, H, I, "triton")
    # correctness vs the torch reference
    T = 1024
    x = (torch.randn(T, H, device="cuda") * 0.5).to(torch.bfloat16).requires_grad_(True)
    logits = torch.randn(T, E, device="cuda")
    w, idx = torch.softmax(logits, -1).topk(K, -1)
    w = (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
    y = ex(x, idx, w)
    g = torch.randn_like(y)
    (y.float() * g.float()).sum().backward()
    gx = x.grad.clone()
    x.grad = None
    ex.impl = "torch"
    y_ref = ex(x, idx, w)
    (y_ref.float() * g.float()).sum().backward()
    rel = lambda a, b: float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm())  # noqa: E731
    out["fwd_rel_err_vs_torch"] = round(rel(y, y_ref), 5)
    out["dx_rel_err_vs_torch"] = round(rel(gx, x.grad), 5)
    out["correct"] = out["fwd_rel_err_vs_torch"] < 2e-2 and out["dx_rel_err_vs_torch"] < 2e-2
    print(f"[kernels] NVFP4 triton vs torch: fwd {out['fwd_rel_err_vs_torch']}, dX {out['dx_rel_err_vs_torch']}", flush=True)

    # speed at real shapes: NVFP4 triton vs bf16 loop (HF eager style) vs torch._grouped_mm (if present)
    gu_bf16 = torch.stack([ex.dense(e)[0] for e in range(E)])  # [E, 2I, H]
    dn_bf16 = torch.stack([ex.dense(e)[1] for e in range(E)])  # [E, H, I]
    ex.impl = "triton"
    speed = {}
    for T in (2048, 8192, 16384):
        xs = (torch.randn(T, H, device="cuda") * 0.5).to(torch.bfloat16).requires_grad_(True)
        lg = torch.randn(T, E, device="cuda")
        ww, ii = torch.softmax(lg, -1).topk(K, -1)
        ww = (ww / ww.sum(-1, keepdim=True)).to(torch.bfloat16)
        gy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

        def nv():
            xs.grad = None
            ex(xs, ii, ww).backward(gy)

        flops = 3 * 2 * T * K * (H * 2 * I + I * H)  # fwd + dX ~ 2 GEMM passes (+1 for act): fwd 1x, dX 1x
        r = {"nvfp4_triton_ms": round(timed(nv) * 1e3, 2)}
        if hasattr(torch, "_grouped_mm"):
            from mosv.nvfp4 import route

            def gm():
                xs.grad = None
                tok, wsort, _, _, ends, _ = route(ii, ww, E)
                xx = xs[tok]
                offs = ends.to(torch.int32)
                h = torch._grouped_mm(xx, gu_bf16.transpose(1, 2), offs=offs)
                gg, uu = h.split(I, -1)
                yy = torch._grouped_mm(F.silu(gg) * uu, dn_bf16.transpose(1, 2), offs=offs) * wsort[:, None]
                torch.zeros_like(xs).index_add(0, tok, yy).backward(gy)

            try:
                r["bf16_grouped_mm_ms"] = round(timed(gm) * 1e3, 2)
            except Exception as e:  # noqa: BLE001
                r["bf16_grouped_mm_ms"] = f"FAILED {type(e).__name__}: {str(e)[:120]}"
        r["nvfp4_tflops_equiv"] = round(flops / (r["nvfp4_triton_ms"] / 1e3) / 1e12, 1)
        speed[T] = r
        print(f"[kernels] experts fwd+dX T={T}: {r}", flush=True)
    out["experts_speed"] = speed
    out["expert_weight_gib"] = {"nvfp4": round(sum(b.numel() for b in (ex.gu_w, ex.gu_s, ex.dn_w, ex.dn_s)) / 2**30 + 
                                              (ex.gu_s2.numel() + ex.dn_s2.numel()) * 4 / 2**30, 3),
                                "bf16": round((gu_bf16.numel() + dn_bf16.numel()) * 2 / 2**30, 3)}
    del gu_bf16, dn_bf16, ex
    torch.cuda.empty_cache()

    # fused CE at vocab 248,320
    from mosv.sft_qwen4 import CrossEntropy

    V, T = 248320, 8192
    wl = (torch.randn(V, H, device="cuda") * 0.02).to(torch.bfloat16)
    lab = torch.randint(0, V, (T,), device="cuda")
    ce = {}
    for mode in ("liger", "cce", "chunked"):
        c = CrossEntropy(mode)
        if c.mode != mode:
            ce[mode] = "unavailable"
            continue
        hid = (torch.randn(T, H, device="cuda")).to(torch.bfloat16).requires_grad_(True)

        def run():
            hid.grad = None
            c.backward(hid, wl, lab)

        try:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            ms = timed(run, 1, 3) * 1e3
            ce[mode] = {"ms": round(ms, 1), "extra_peak_gib": round((torch.cuda.max_memory_allocated() - base) / 2**30, 2)}
        except Exception as e:  # noqa: BLE001
            ce[mode] = f"FAILED {type(e).__name__}: {str(e)[:160]}"
        print(f"[kernels] CE {mode}: {ce[mode]}", flush=True)
    out["cross_entropy_T8192"] = ce
    REPORT["kernels"] = out


ENGLISH = ("The old lighthouse keeper climbed the spiral stairs every evening, counting each step as his father had "
           "taught him. At the top he wiped the salt from the great lens, lit the lamp, and watched the beam sweep "
           "across the dark water toward the fishing boats that were still making their way home before the storm.")


def stage_e2e(model_id: str, layers: tuple[int, ...], lengths: list[int]):
    from mosv.experts_qwen3 import Steer
    from mosv.qwen4 import load_qwen4
    from mosv.sft_qwen4 import CrossEntropy, enable_checkpointing_support, forward_hidden, set_checkpointing, shifted_labels, speed_flags

    speed_flags()
    out = {"model": model_id, "layers": list(layers)}
    t0 = time.time()
    model, tok = load_qwen4(model_id, device="cuda", ple_device="cuda")
    out["load_s"] = round(time.time() - t0, 1)
    out["weights_vram_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[e2e] loaded in {out['load_s']}s, {out['weights_vram_gib']} GiB", flush=True)

    ids = torch.tensor(tok(ENGLISH)["input_ids"], device="cuda")
    with torch.no_grad():
        h = forward_hidden(model, ids)
        l, n = CrossEntropy.evaluate(h, model.lm_head.weight, shifted_labels(ids, 1))
    out["sanity_english_nll"] = round(l / n, 3)
    out["sanity_ok"] = l / n < 4.0
    print(f"[e2e] sanity NLL on plain English = {out['sanity_english_nll']} (expect ~1.5-3.5)", flush=True)

    width = int(model.config.hidden_size)
    steer = Steer(["none", "story"], width, "cuda", ff=256, layers=layers, seed=0, force_expert=1)
    steer.attach(model)
    enable_checkpointing_support(model)
    ce = CrossEntropy("auto")
    out["loss_mode"] = ce.mode
    first = min(layers)
    vocab = int(model.config.vocab_size)
    runs = {}
    for T in lengths:
        for ckpt in (False, True):
            key = f"T{T}_ckpt{int(ckpt)}"
            try:
                x = torch.randint(1000, vocab - 1000, (T,), device="cuda")
                lab = shifted_labels(x, T // 4)
                set_checkpointing(model, first, ckpt)

                def step():
                    for p in steer.parameters():
                        p.grad = None
                    ce.backward(forward_hidden(model, x), model.lm_head.weight, lab)

                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                dt = timed(step, 1, 2)
                runs[key] = {"sec": round(dt, 3), "tok_s": round(T / dt), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            except torch.cuda.OutOfMemoryError:
                runs[key] = "OOM"
                torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001
                runs[key] = f"FAILED {type(e).__name__}: {str(e)[:200]}"
            print(f"[e2e] {key}: {runs[key]}", flush=True)
    out["fwd_bwd"] = runs

    # which kernels dominate one 8K step (fla vs torch fallback for GDN, our NVFP4 kernels, attention)
    try:
        from torch.profiler import ProfilerActivity, profile

        x = torch.randint(1000, vocab - 1000, (8192,), device="cuda")
        set_checkpointing(model, first, False)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            ce.backward(forward_hidden(model, x), model.lm_head.weight, shifted_labels(x, 2048))
            torch.cuda.synchronize()
        rows = sorted(prof.key_averages(), key=lambda e: getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0)), reverse=True)[:25]
        tot = sum(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0)) for e in prof.key_averages())
        out["top_kernels_8k"] = [{"name": e.key[:90], "ms": round(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0)) / 1e3, 2),
                                  "pct": round(100 * getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0)) / max(tot, 1), 1)} for e in rows]
        for r in out["top_kernels_8k"][:15]:
            print(f"[e2e] {r['pct']:5.1f}% {r['ms']:8.2f} ms  {r['name']}", flush=True)
    except Exception as e:  # noqa: BLE001
        out["top_kernels_8k"] = f"FAILED {type(e).__name__}: {e}"
    REPORT["e2e"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="env,kernels")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--layers", default="11,15,19,23,27,31")
    ap.add_argument("--lengths", default="2048,8192,16384,26624")
    ap.add_argument("--out", default="/content/work/probe_report.json")
    a = ap.parse_args()
    stages = a.stage.split(",")
    for st in stages:
        t = time.time()
        try:
            if st == "env":
                stage_env()
            elif st == "kernels":
                stage_kernels()
            elif st == "e2e":
                stage_e2e(a.model, tuple(int(v) for v in a.layers.split(",")), [int(v) for v in a.lengths.split(",")])
        except Exception as e:  # noqa: BLE001
            REPORT[st] = {"FAILED": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
            print(REPORT[st]["trace"], flush=True)
        REPORT.setdefault("seconds", {})[st] = round(time.time() - t, 1)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
    print(f"[probe] report -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
