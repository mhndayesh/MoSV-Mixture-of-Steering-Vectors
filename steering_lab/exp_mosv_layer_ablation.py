"""Dual-GPU Layer Ablation on the SAME trained MoSV SFT-v3 Story Expert (Qwen3-4B).

Tests the user's hypothesis directly:
  Our trained SFT-v3 expert (steer_sft_best.pt) sits at layers (9, 18, 27) of Qwen3-4B (36 layers).
  What happens when we remove the beginning (L9) and/or ending (L27) layers and keep ONLY the middle (L18)
  — using the exact same trained weights, zero retraining?

Runs 8 conditions in parallel across GPU 0 and GPU 1 (isolated processes, Windows OwnedJob,
WDDM VRAM caps <= 13.6 / 13.2 GiB):
  GPU 0: base (), all3_d1.0 (9,18,27 @ 1.0), all3_d0.5 (9,18,27 @ 0.5), mid_only_d1.0 (18 @ 1.0)
  GPU 1: mid_only_d0.5 (18 @ 0.5), early_mid_d1.0 (9,18 @ 1.0), early_only_d1.0 (9 @ 1.0), deep_only_d1.0 (27 @ 1.0)

Measures:
  1. Token-weighted held-out loss & perplexity on 16 unseen published-novel excerpts (eval_v6_v7_long_horizon.jsonl).
  2. Generation on 6 creative writing prompts (including the 1952 noir watch detail test):
     AI-cliché count, distinct-2, 4-gram repetition, word count, and full text samples.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(r"c:\projects\ll steering  playground\MoSV-Mixture-of-Steering-Vectors")
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL_DIR = r"C:\llm\models\qwen3-4b-steer\hf"
CKPT_PATH = REPO / "checkpoints" / "qwen4b" / "sft_1exp_ff512_round2" / "steer_sft_best.pt"
EVAL_JSONL = REPO / "data_review" / "qwen4b" / "v7_novels_round2" / "eval_v6_v7_long_horizon.jsonl"

EVAL_MAX_ROWS = 16
EVAL_MAX_TOKENS = 1536
GEN_MAX_NEW = 220

TEST_PROMPTS = [
    {
        "id": "noir_1952_watch",
        "prompt": (
            "Write a short opening scene (about 150 words) set in 1952 Chicago. "
            "A tired private detective sits in a rain-streaked diner staring at a broken wristwatch "
            "that stopped at 3:14, waiting for a woman who promised to bring the missing ledger."
        ),
        "must_include": ["watch", "3:14"],
    },
    {
        "id": "lighthouse_storm",
        "prompt": (
            "Write a vivid, grounded fiction paragraph (about 150 words) about a lighthouse keeper "
            "hearing a knock on the heavy oak door at the base of the tower during a winter gale."
        ),
        "must_include": [],
    },
    {
        "id": "subtext_dialogue",
        "prompt": (
            "Write a tense short dialogue scene (about 150 words) between two estranged brothers "
            "clearing out their late father's workshop. Neither mentions the money directly, "
            "but both know the other is looking for it."
        ),
        "must_include": [],
    },
    {
        "id": "brass_key_drawer",
        "prompt": (
            "Write a short literary passage (about 150 words) about an old brass key found "
            "taped to the underside of a desk drawer in an inherited house."
        ),
        "must_include": ["key"],
    },
    {
        "id": "airport_reunion",
        "prompt": (
            "Write a short scene (about 150 words) about two people who haven't spoken in ten years "
            "spotting each other across an airport gate at midnight."
        ),
        "must_include": [],
    },
    {
        "id": "submarine_leak",
        "prompt": (
            "Write a taut, realistic thriller paragraph (about 150 words) set inside a deep-sea "
            "research submersible when the chief engineer notices a hairline crack in the viewport."
        ),
        "must_include": [],
    },
]

AI_CLICHES = [
    r"\btestament to\b",
    r"\btapestry\b",
    r"\bsymphony of\b",
    r"\bkaleidoscope\b",
    r"\bweight of\b",
    r"\bsilence stretched\b",
    r"\bbreath hitched\b",
    r"\bcouldn't help but\b",
    r"\bshiver down\b",
    r"\bheart hammered\b",
    r"\bair was thick with\b",
    r"\ba reminder of\b",
    r"\blingered in the air\b",
    r"\bshadows danced\b",
    r"\bin the dim light\b",
    r"\bseemed to hold its breath\b",
    r"\bsense of\b",
    r"\bunspoken\b",
    r"\beyes widened\b",
    r"\bheart pounded\b",
]

GPU0_CONFIGS = [
    {"name": "base", "layers": [], "dial": 0.0},
    {"name": "all3_d1.0", "layers": [9, 18, 27], "dial": 1.0},
    {"name": "all3_d0.5", "layers": [9, 18, 27], "dial": 0.5},
    {"name": "mid_only_d1.0", "layers": [18], "dial": 1.0},
]

GPU1_CONFIGS = [
    {"name": "mid_only_d0.5", "layers": [18], "dial": 0.5},
    {"name": "early_mid_d1.0", "layers": [9, 18], "dial": 1.0},
    {"name": "early_only_d1.0", "layers": [9], "dial": 1.0},
    {"name": "deep_only_d1.0", "layers": [27], "dial": 1.0},
]


def text_metrics(text: str, must_include: list[str]) -> dict:
    words = re.findall(r"[a-z']+", text.lower())
    n = len(words)
    bigrams = [tuple(words[i:i + 2]) for i in range(max(n - 1, 0))]
    d2 = len(set(bigrams)) / max(len(bigrams), 1)
    fourgrams = [tuple(words[i:i + 4]) for i in range(max(n - 3, 0))]
    rep4 = 1.0 - (len(set(fourgrams)) / len(fourgrams)) if fourgrams else 0.0
    cliches = []
    for pat in AI_CLICHES:
        found = re.findall(pat, text, flags=re.IGNORECASE)
        if found:
            cliches.extend(found)
    hits_req = sum(1 for kw in must_include if kw.lower() in text.lower())
    return {
        "word_count": n,
        "distinct2": round(d2, 4),
        "rep4_rate": round(rep4, 4),
        "cliche_count": len(cliches),
        "cliches": cliches,
        "req_hits": hits_req,
        "req_total": len(must_include),
        "collapsed": bool(rep4 >= 0.20 or d2 < 0.45 or n < 30),
    }


def load_eval_rows(tok) -> list[tuple[list[int], int]]:
    rows = []
    with open(EVAL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if len(rows) >= EVAL_MAX_ROWS:
                break
            obj = json.loads(line)
            prompt_txt = obj.get("prompt", "")
            target_txt = obj.get("target", obj.get("response", obj.get("completion", "")))
            if not prompt_txt or not target_txt:
                continue
            p_str = tok.apply_chat_template(
                [{"role": "user", "content": prompt_txt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            p_ids = tok.encode(p_str, add_special_tokens=False)
            t_ids = tok.encode(target_txt, add_special_tokens=False)
            # Keep prompt up to 512 tokens (tail) + target up to remaining budget
            if len(p_ids) > 512:
                p_ids = p_ids[-512:]
            rem = EVAL_MAX_TOKENS - len(p_ids)
            if rem < 128:
                continue
            t_ids = t_ids[:rem]
            rows.append((p_ids + t_ids, len(p_ids)))
    return rows


def run_worker(worker_id: int, vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(REPO))
    from mosv.experts_qwen3 import Steer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    print(f"[GPU{worker_id}] loaded Qwen3-4B in {time.time()-t0:.1f}s", flush=True)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    eval_rows = load_eval_rows(tok)
    print(f"[GPU{worker_id}] loaded {len(eval_rows)} held-out novel excerpts", flush=True)

    formatted_prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for item in TEST_PROMPTS
    ]
    enc_gen = tok(formatted_prompts, return_tensors="pt", padding=True).to("cuda:0")
    gen_plen = enc_gen["input_ids"].shape[1]

    configs = GPU0_CONFIGS if worker_id == 0 else GPU1_CONFIGS
    results = {}

    for cfg in configs:
        c_t0 = time.time()
        name = cfg["name"]
        active_layers = tuple(cfg["layers"])
        dial = float(cfg["dial"])

        steer = None
        if active_layers and dial > 0.0:
            steer = Steer(
                classes=ckpt["classes"],
                width=ckpt["width"],
                device="cuda:0",
                ff=ckpt["ff"],
                layers=tuple(ckpt["layers"]),
                dial=dial,
                force_expert=1,
            )
            steer.load(ckpt)
            # Attach ONLY the requested subset of layers!
            for li in active_layers:
                steer.hooks.append(model.model.layers[li].mlp.register_forward_hook(steer._hook(li)))

        # 1. Held-out real-novel perplexity
        loss_sum = 0.0
        tok_sum = 0
        with torch.no_grad():
            for ids, plen in eval_rows:
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                out = model(input_ids=inp, use_cache=False)
                # Shift logits for target tokens only [plen-1 : -1] predicting [plen :]
                logits = out.logits[0, plen - 1:-1, :].float()
                targets = inp[0, plen:]
                loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
                tok_sum += int(targets.numel())
                del inp, out, logits, targets
        eval_loss = loss_sum / max(tok_sum, 1)
        eval_ppl = math.exp(eval_loss)
        torch.cuda.empty_cache()

        # 2. Creative generation on 6 prompts
        with torch.no_grad():
            torch.manual_seed(42)
            gen = model.generate(
                **enc_gen,
                max_new_tokens=GEN_MAX_NEW,
                do_sample=True,
                temperature=0.75,
                top_p=0.85,
                top_k=20,
                repetition_penalty=1.05,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        texts = [t.strip() for t in tok.batch_decode(gen[:, gen_plen:], skip_special_tokens=True)]
        del gen
        torch.cuda.empty_cache()

        if steer is not None:
            for h in steer.hooks:
                h.remove()
            del steer
            torch.cuda.empty_cache()

        samples = []
        for item, txt in zip(TEST_PROMPTS, texts):
            samples.append({
                "id": item["id"],
                "prompt": item["prompt"],
                "text": txt,
                **text_metrics(txt, item["must_include"]),
            })

        total_cliches = sum(s["cliche_count"] for s in samples)
        mean_d2 = float(np.mean([s["distinct2"] for s in samples]))
        mean_rep4 = float(np.mean([s["rep4_rate"] for s in samples]))
        collapse_rate = float(np.mean([s["collapsed"] for s in samples]))
        noir_req = f"{samples[0]['req_hits']}/{samples[0]['req_total']}"

        results[name] = {
            "layers": list(active_layers),
            "dial": dial,
            "eval_loss": round(eval_loss, 4),
            "eval_ppl": round(eval_ppl, 3),
            "eval_tokens": tok_sum,
            "total_cliches": total_cliches,
            "mean_distinct2": round(mean_d2, 4),
            "mean_rep4": round(mean_rep4, 4),
            "collapse_rate": round(collapse_rate, 4),
            "noir_watch_check": noir_req,
            "seconds": round(time.time() - c_t0, 1),
            "samples": samples,
        }
        print(
            f"[GPU{worker_id}] {name:<15} | layers={str(list(active_layers)):<12} dial={dial} | "
            f"novel_ppl={eval_ppl:.2f} (loss={eval_loss:.4f}) | cliches={total_cliches} "
            f"d2={mean_d2:.3f} rep4={mean_rep4:.3f} noir={noir_req} ({time.time()-c_t0:.1f}s)",
            flush=True,
        )

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out_file = OUT / f"exp_mosv_layer_ablation_gpu{worker_id}.json"
    out_file.write_text(json.dumps({"worker": worker_id, "peak_vram_gib": peak_vram, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GPU{worker_id}] DONE in {time.time()-t0:.1f}s, peak VRAM={peak_vram} GiB", flush=True)


class OwnedJob:
    def __init__(self) -> None:
        self.handle = None
        if os.name == "nt":
            k32 = ctypes.windll.kernel32
            self.handle = k32.CreateJobObjectW(None, None)
            class BASIC(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]
            class IO(ctypes.Structure):
                _fields_ = [(f, ctypes.c_uint64) for f in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
            class EXT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", BASIC),
                    ("IoInfo", IO),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]
            info = EXT()
            info.BasicLimitInformation.LimitFlags = 0x2000
            k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))

    def assign(self, proc: subprocess.Popen) -> None:
        if self.handle:
            ctypes.windll.kernel32.AssignProcessToJobObject(self.handle, int(proc._handle))

    def close(self) -> None:
        if self.handle:
            ctypes.windll.kernel32.CloseHandle(self.handle)
            self.handle = None


def gpu_env(gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["ROCM_SDK_TARGET_FAMILY"] = "gfx120X-all"
    env["ROCM_BOOTSTRAP_DISABLE_DETECTION"] = "1"
    env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
    return env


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

    w0 = json.loads((OUT / "exp_mosv_layer_ablation_gpu0.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT / "exp_mosv_layer_ablation_gpu1.json").read_text(encoding="utf-8"))
    merged = {
        "experiment": "exp_mosv_sft_v3_layer_ablation",
        "model": MODEL_DIR,
        "checkpoint": str(CKPT_PATH),
        "total_wall_seconds": round(time.time() - t0, 1),
        "gpu0_peak_vram_gib": w0["peak_vram_gib"],
        "gpu1_peak_vram_gib": w1["peak_vram_gib"],
        "conditions": {**w0["results"], **w1["results"]},
    }
    out_path = OUT / "exp_mosv_sft_v3_layer_ablation.json"
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 86)
    print(f"MoSV SFT-v3 LAYER ABLATION COMPLETE in {merged['total_wall_seconds']}s "
          f"(VRAM GPU0={merged['gpu0_peak_vram_gib']} GiB, GPU1={merged['gpu1_peak_vram_gib']} GiB)")
    print("=" * 86)
    order = ["base", "early_only_d1.0", "mid_only_d1.0", "mid_only_d0.5", "deep_only_d1.0", "early_mid_d1.0", "all3_d0.5", "all3_d1.0"]
    print(f"{'Condition':<16} {'Layers':<12} {'Dial':<5} {'Novel PPL':<10} {'Loss':<8} {'Cliches':<8} {'Dist2':<7} {'Rep4':<6} {'Noir'}")
    print("-" * 86)
    for k in order:
        r = merged["conditions"][k]
        print(f"{k:<16} {str(r['layers']):<12} {r['dial']:<5} {r['eval_ppl']:<10.2f} {r['eval_loss']:<8.4f} {r['total_cliches']:<8} {r['mean_distinct2']:<7.3f} {r['mean_rep4']:<6.3f} {r['noir_watch_check']}")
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
