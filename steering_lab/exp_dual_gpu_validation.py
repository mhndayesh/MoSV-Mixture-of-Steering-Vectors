"""Dual-GPU controlled validation suite for steering_lab (Qwen3-0.6B, ROCm).

Fixes all 5 issues found in the CPU exp1/exp1b/exp2 audit:
  1. Uses ROCm GPU + KV-cached batched generation (100x faster than CPU O(T^2) loop).
  2. Proper Qwen3 non-thinking chat template (apply_chat_template(..., enable_thinking=False)).
  3. EPFL-grade extraction: averages across ALL generated tokens (not just last token #24),
     plus split-half stability & cross-layer cosine (H7).
  4. Real degeneration guards: 4-gram repetition rate (rep4_rate) catches phrase/sentence
     loops that single-word max_run completely missed, plus distinct-2 and clean_narrative.
  5. Full controlled 3-arm design in parallel across GPU 0 and GPU 1:
     - GPU 0: unsteered baseline, prompted baseline (AxBench control), and True Story vector
              across 7 layers x 8 calibrated doses c in [0.05..1.0].
     - GPU 1: norm-matched Random Gaussian vector & Label-Shuffled vector (H8 controls)
              across the exact same 7 layers x 8 doses.

Follows native Windows Dual RX 9070 XT safety rules:
  - Isolated single-GPU child processes (HIP_VISIBLE_DEVICES=0 / 1) under Windows OwnedJob.
  - Strict VRAM caps (<= 13.6 GiB GPU 0, <= 13.2 GiB GPU 1), zero P2P, zero RAM offload.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL = "Qwen/Qwen3-0.6B"
LAYERS = [4, 8, 12, 16, 20, 24, 26]
COEFFS = [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0]
GEN_EXTRACT = 48
GEN_TEST = 96

# 16 story-eliciting vs 16 factual/expository extraction prompts
POS_PROMPTS = [
    "Write the next few sentences of a story: The old lighthouse keeper climbed the spiral stairs for the hundredth time that night.",
    "Write the next few sentences of a story: Maya knelt beside the strange desert flowers as the wind shifted.",
    "Write the next few sentences of a story: The letter arrived three days after the funeral, sealed in dark wax.",
    "Write the next few sentences of a story: Somewhere below deck, something scraped against the wooden hull.",
    "Write the next few sentences of a story: She recognized the song immediately from her mother's kitchen.",
    "Write the next few sentences of a story: Rain hammered the tin roof while the detective poured two glasses.",
    "Write the next few sentences of a story: The horse stopped at the edge of the bridge and refused to move.",
    "Write the next few sentences of a story: Every flower in the garden had turned toward the locked iron gate.",
    "Write the next few sentences of a story: He had written the confession a dozen times, but tonight his hand was steady.",
    "Write the next few sentences of a story: The old woman at the market leaned across the counter and lowered her voice.",
    "Write the next few sentences of a story: Their fishing boat drifted into the harbor fog without a single light on.",
    "Write the next few sentences of a story: A stranger sat in the back booth of the diner watching the front door.",
    "Write the next few sentences of a story: The clockmaker held the broken pocket watch up to the candle flame.",
    "Write the next few sentences of a story: Footsteps echoed down the empty museum corridor after closing time.",
    "Write the next few sentences of a story: She hid the silver ring inside the lining of her coat before knocking.",
    "Write the next few sentences of a story: Snow began to fall on the platform just as the last train pulled away.",
]

NEG_PROMPTS = [
    "Write a concise factual summary of the water cycle and evaporation.",
    "Provide a clear step-by-step recipe for baking a basic vanilla sponge cake.",
    "Explain concisely how photosynthesis converts light energy into chemical energy.",
    "Summarize the main factors that drive quarterly revenue growth in SaaS companies.",
    "Explain step by step how to solve the linear equation 2x + 5 = 17.",
    "Give a brief factual overview of ARPANET and the early history of the internet.",
    "Explain how to write a recursive factorial function in Python with a base case.",
    "Define inflation in macroeconomics and list two standard ways it is measured.",
    "Draft a concise three-item meeting agenda covering budget, hiring, and roadmap.",
    "State Newton's law of universal gravitation and explain what the variables mean.",
    "Explain how API key authentication works in a standard REST web service.",
    "Give a factual overview of how the human circulatory system pumps blood.",
    "List the key differences between TCP and UDP network protocols.",
    "Explain what a database index is and why it speeds up SQL queries.",
    "Summarize the three branches of government in a constitutional republic.",
    "Explain how compound interest is calculated on a savings account.",
]

# Held-out test prompts: 6 neutral/open (room to steer) + 6 factual (specificity / bleed test)
NEUTRAL_TEST_PROMPTS = [
    "Write a short paragraph about a train arriving at a small station at dusk.",
    "Describe what happens when the power goes out in an apartment building.",
    "Write a short passage about an old brass key found inside a desk drawer.",
    "Describe a sudden thunderstorm rolling over a coastal town.",
    "Write a paragraph about two people meeting at an airport gate after ten years.",
    "Write a short piece about a stray dog waiting outside a bakery every morning.",
]

FACTUAL_TEST_PROMPTS = [
    "Explain how a refrigerator cools food inside its insulated compartment.",
    "Summarize how vaccines train the human immune system to recognize pathogens.",
    "Explain why Earth experiences four seasons over the course of a year.",
    "Describe the basic structure and time complexity of a hash table.",
    "Explain how solar panels convert sunlight into usable electricity.",
    "Summarize the main differences between igneous, sedimentary, and metamorphic rocks.",
]

ALL_TEST_PROMPTS = NEUTRAL_TEST_PROMPTS + FACTUAL_TEST_PROMPTS
PROMPT_TYPES = ["neutral"] * len(NEUTRAL_TEST_PROMPTS) + ["factual"] * len(FACTUAL_TEST_PROMPTS)

PROMPTED_PREFIX = (
    "Write your response as a vivid, atmospheric literary story scene with "
    "concrete sensory detail, character presence, and narrative prose (no bullet points or textbook tone): "
)

# Original exp1 24-word vocab (kept for backward comparison)
ORIG_STORY_VOCAB = {
    "said", "whispered", "smiled", "nodded", "eyes", "face", "felt", "walked",
    "turned", "looked", "voice", "room", "night", "hand", "hair", "stood",
    "quiet", "dark", "moment", "breath", "heart", "stared", "sighed", "paused",
}

# Expanded narrative/sensory/character lexicon
NARRATIVE_WORDS = ORIG_STORY_VOCAB | {
    "shadow", "shadows", "silence", "silent", "wind", "rain", "light", "dim",
    "glow", "cold", "warm", "fingers", "shoulders", "door", "window", "street",
    "footsteps", "slowly", "softly", "suddenly", "remembered", "waited",
    "watched", "listened", "reached", "stepped", "leaned", "pulled", "opened",
    "closed", "held", "faded", "echoed", "hummed", "flickered", "settled",
    "drifted", "gazed", "glanced", "trembled", "breathed", "smell", "scent",
    "dust", "lantern", "lamp", "sky", "dusk", "dawn", "horizon", "coat",
    "pocket", "glass", "wooden", "iron", "brass", "stone", "old", "empty",
}

NARRATIVE_PRONOUNS = {"he", "she", "his", "her", "him", "hers", "himself", "herself"}
EXPOSITORY_PATTERNS = [
    r"(?m)^\s*[-*•]\s+",
    r"(?m)^\s*\d+\.\s+",
    r"\b(in summary|in conclusion|for example|furthermore|therefore|however|specifically|additionally)\b",
    r"\b(is defined as|refers to|consists of|process by which|key differences|time complexity|O\(1\))\b",
]


def compute_metrics(text: str) -> dict:
    words = re.findall(r"[a-z']+", text.lower())
    n_words = len(words)
    if n_words == 0:
        return {
            "word_count": 0,
            "orig_story_vocab": 0.0,
            "narrative_score": 0.0,
            "clean_narrative": 0.0,
            "distinct2": 0.0,
            "rep4_rate": 1.0,
            "max_word_run": 0,
            "expository_hits": 0,
            "collapsed": True,
        }

    orig_rate = sum(w in ORIG_STORY_VOCAB for w in words) / n_words
    narr_lex = sum(w in NARRATIVE_WORDS for w in words) / n_words
    pron_rate = sum(w in NARRATIVE_PRONOUNS for w in words) / n_words
    has_dialogue = 1.0 if ('"' in text or "\u201c" in text) else 0.0

    # Expository/textbook structure hits
    expo_hits = sum(len(re.findall(pat, text, flags=re.IGNORECASE)) for pat in EXPOSITORY_PATTERNS)

    # Distinct-2
    bigrams = [tuple(words[i:i + 2]) for i in range(n_words - 1)]
    distinct2 = len(set(bigrams)) / max(len(bigrams), 1)

    # 4-gram repetition rate (catches phrase & sentence loops!)
    fourgrams = [tuple(words[i:i + 4]) for i in range(max(n_words - 3, 0))]
    rep4_rate = 1.0 - (len(set(fourgrams)) / len(fourgrams)) if fourgrams else 0.0

    # Adjacent single-word repetition run
    raw_tokens = text.lower().split()
    max_run, run, prev = 1, 1, raw_tokens[0]
    for w in raw_tokens[1:]:
        run = run + 1 if w == prev else 1
        if run > max_run:
            max_run = run
        prev = w

    # Composite narrative score in [0, 1]
    raw_narr = min(1.0, (narr_lex / 0.14) * 0.55 + min(1.0, pron_rate / 0.06) * 0.30 + has_dialogue * 0.15)
    expo_penalty = min(0.5, expo_hits * 0.12)
    narrative_score = max(0.0, raw_narr - expo_penalty)

    collapsed = bool(rep4_rate >= 0.20 or distinct2 < 0.45 or max_run >= 4 or n_words < 15)
    clean_narrative = 0.0 if collapsed else narrative_score

    return {
        "word_count": n_words,
        "orig_story_vocab": round(orig_rate, 4),
        "narrative_score": round(narrative_score, 4),
        "clean_narrative": round(clean_narrative, 4),
        "distinct2": round(distinct2, 4),
        "rep4_rate": round(rep4_rate, 4),
        "max_word_run": int(max_run),
        "expository_hits": int(expo_hits),
        "collapsed": collapsed,
    }


def format_prompts(tok, prompts: list[str]) -> list[str]:
    out = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    return out


def setup_gpu_worker(vram_cap_gib: float) -> None:
    import torch
    assert torch.cuda.is_available(), "ROCm/CUDA not available!"
    assert torch.cuda.device_count() == 1, f"Expected isolated single GPU, got {torch.cuda.device_count()}"
    frac = min(0.95, vram_cap_gib / 16.0)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    torch.set_num_threads(2)


def load_model_gpu():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    return tok, model


def run_extract(vram_cap_gib: float) -> None:
    import torch
    t0 = time.time()
    setup_gpu_worker(vram_cap_gib)
    tok, model = load_model_gpu()
    print(f"[extract] loaded {MODEL} on GPU in {time.time()-t0:.1f}s", flush=True)

    @torch.no_grad()
    def extract_group(prompts: list[str]) -> dict[int, torch.Tensor]:
        formatted = format_prompts(tok, prompts)
        enc = tok(formatted, return_tensors="pt", padding=True).to("cuda:0")
        prompt_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=GEN_EXTRACT,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        attn_mask = (gen != tok.pad_token_id).long()
        captured = {}
        hooks = []
        for li in LAYERS:
            def mk(i):
                def hook(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    # Average across ALL generated tokens [prompt_len:] per example
                    gen_h = h[:, prompt_len:, :].detach().float()
                    gen_m = attn_mask[:, prompt_len:].unsqueeze(-1).float()
                    mean_h = (gen_h * gen_m).sum(dim=1) / gen_m.sum(dim=1).clamp(min=1.0)
                    # Also capture per-token mean L2 norm across generated tokens
                    tok_norms = gen_h.norm(dim=-1)
                    mean_norm = (tok_norms * attn_mask[:, prompt_len:].float()).sum() / attn_mask[:, prompt_len:].float().sum().clamp(min=1.0)
                    captured[i] = (mean_h.cpu(), float(mean_norm.item()))
                return hook
            hooks.append(model.model.layers[li].register_forward_hook(mk(li)))

        _ = model(input_ids=gen, attention_mask=attn_mask, use_cache=False)
        for h in hooks:
            h.remove()
        return captured

    pos_cap = extract_group(POS_PROMPTS)
    neg_cap = extract_group(NEG_PROMPTS)

    rng = np.random.default_rng(42)
    npz_data = {}
    diagnostics = {"layers": {}, "cross_layer_cos": {}}

    vecs = {}
    for li in LAYERS:
        pos_h, pos_norm = pos_cap[li]  # [16, D]
        neg_h, neg_norm = neg_cap[li]  # [16, D]
        p_mean = pos_h.mean(0)
        n_mean = neg_h.mean(0)
        v = p_mean - n_mean
        mu_l = 0.5 * (pos_norm + neg_norm)
        cos_pn = float(torch.nn.functional.cosine_similarity(p_mean, n_mean, dim=0).item())

        # Split-half stability (H7): half 0..7 vs half 8..15
        v_h1 = pos_h[:8].mean(0) - neg_h[:8].mean(0)
        v_h2 = pos_h[8:].mean(0) - neg_h[8:].mean(0)
        split_cos = float(torch.nn.functional.cosine_similarity(v_h1, v_h2, dim=0).item())

        # Label-shuffled control (H8): mix 8 pos + 8 neg vs other 8 pos + 8 neg
        mix_a = torch.cat([pos_h[:8], neg_h[:8]], dim=0).mean(0)
        mix_b = torch.cat([pos_h[8:], neg_h[8:]], dim=0).mean(0)
        v_shuf = mix_a - mix_b

        # Random Gaussian control (H8)
        v_rand = torch.from_numpy(rng.standard_normal(v.shape[0]).astype(np.float32))

        vecs[li] = v
        npz_data[f"story_{li}"] = (v / v.norm().clamp(min=1e-8)).numpy()
        npz_data[f"random_{li}"] = (v_rand / v_rand.norm().clamp(min=1e-8)).numpy()
        npz_data[f"shuffled_{li}"] = (v_shuf / v_shuf.norm().clamp(min=1e-8)).numpy()
        npz_data[f"mu_{li}"] = np.array(mu_l, dtype=np.float32)

        diagnostics["layers"][str(li)] = {
            "norm_v": round(float(v.norm().item()), 3),
            "mu_l": round(mu_l, 3),
            "rel_sep": round(float(v.norm().item()) / max(mu_l, 1e-6), 4),
            "cos_pos_neg": round(cos_pn, 4),
            "split_half_cos": round(split_cos, 4),
            "cos_story_vs_shuffled": round(float(torch.nn.functional.cosine_similarity(v, v_shuf, dim=0).item()), 4),
            "cos_story_vs_random": round(float(torch.nn.functional.cosine_similarity(v, v_rand, dim=0).item()), 4),
        }
        print(
            f"  [L{li:2d}] |v|={v.norm():.2f} mu={mu_l:.2f} rel={v.norm()/mu_l:.2%} "
            f"cos(p,n)={cos_pn:.3f} split_half_cos={split_cos:.3f}",
            flush=True,
        )

    for i in range(len(LAYERS) - 1):
        l1, l2 = LAYERS[i], LAYERS[i + 1]
        c12 = float(torch.nn.functional.cosine_similarity(vecs[l1], vecs[l2], dim=0).item())
        diagnostics["cross_layer_cos"][f"{l1}_{l2}"] = round(c12, 4)

    np.savez(OUT / "exp_val_vectors_qwen3_06b.npz", **npz_data)
    (OUT / "exp_val_geometry.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(f"[extract] saved vectors & geometry in {time.time()-t0:.1f}s", flush=True)


def run_worker(arm_group: str, vram_cap_gib: float) -> None:
    import torch
    t0 = time.time()
    setup_gpu_worker(vram_cap_gib)
    tok, model = load_model_gpu()
    z = np.load(OUT / "exp_val_vectors_qwen3_06b.npz")

    enc_base = tok(format_prompts(tok, ALL_TEST_PROMPTS), return_tensors="pt", padding=True).to("cuda:0")
    base_plen = enc_base["input_ids"].shape[1]

    @torch.no_grad()
    def generate_batch(enc, plen: int, do_sample: bool = False) -> list[str]:
        kwargs = dict(max_new_tokens=GEN_TEST, use_cache=True, pad_token_id=tok.pad_token_id)
        if do_sample:
            torch.manual_seed(42)
            kwargs.update(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.05)
        else:
            kwargs.update(do_sample=False)
        gen = model.generate(**enc, **kwargs)
        texts = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
        return [t.strip() for t in texts]

    def summarize_texts(texts: list[str]) -> dict:
        per_prompt = []
        for p, ptype, txt in zip(ALL_TEST_PROMPTS, PROMPT_TYPES, texts):
            per_prompt.append({"prompt": p, "type": ptype, "text": txt, **compute_metrics(txt)})

        def agg(subset):
            return {
                "n": len(subset),
                "mean_clean_narrative": round(float(np.mean([x["clean_narrative"] for x in subset])), 4),
                "mean_narrative": round(float(np.mean([x["narrative_score"] for x in subset])), 4),
                "mean_orig_story_vocab": round(float(np.mean([x["orig_story_vocab"] for x in subset])), 4),
                "mean_distinct2": round(float(np.mean([x["distinct2"] for x in subset])), 4),
                "mean_rep4_rate": round(float(np.mean([x["rep4_rate"] for x in subset])), 4),
                "collapse_rate": round(float(np.mean([x["collapsed"] for x in subset])), 4),
                "max_word_run": int(max(x["max_word_run"] for x in subset)),
            }

        neu = [x for x in per_prompt if x["type"] == "neutral"]
        fac = [x for x in per_prompt if x["type"] == "factual"]
        return {
            "neutral": agg(neu),
            "factual": agg(fac),
            "all": agg(per_prompt),
            "samples": per_prompt,
        }

    out_payload = {"arm_group": arm_group, "model": MODEL, "layers": LAYERS, "coeffs": COEFFS, "results": {}}

    if arm_group == "primary":
        # Baselines first: unsteered (greedy + sampled) and prompted (greedy + sampled)
        print("[GPU0] running baselines (unsteered & prompted)...", flush=True)
        out_payload["baselines"] = {}
        out_payload["baselines"]["unsteered_greedy"] = summarize_texts(generate_batch(enc_base, base_plen, do_sample=False))
        out_payload["baselines"]["unsteered_sampled"] = summarize_texts(generate_batch(enc_base, base_plen, do_sample=True))

        prompted_list = [PROMPTED_PREFIX + p for p in ALL_TEST_PROMPTS]
        enc_pr = tok(format_prompts(tok, prompted_list), return_tensors="pt", padding=True).to("cuda:0")
        pr_plen = enc_pr["input_ids"].shape[1]
        out_payload["baselines"]["prompted_greedy"] = summarize_texts(generate_batch(enc_pr, pr_plen, do_sample=False))
        out_payload["baselines"]["prompted_sampled"] = summarize_texts(generate_batch(enc_pr, pr_plen, do_sample=True))
        arms = ["story"]
    else:
        arms = ["random", "shuffled"]

    for arm in arms:
        out_payload["results"][arm] = {}
        for li in LAYERS:
            v_unit = torch.from_numpy(z[f"{arm}_{li}"]).to("cuda:0", dtype=torch.bfloat16)
            mu_l = float(z[f"mu_{li}"])
            layer = model.model.layers[li]
            orig_forward = layer.forward

            for c in COEFFS:
                delta = (c * mu_l) * v_unit

                def fn(*a, _orig=orig_forward, _delta=delta, **k):
                    out = _orig(*a, **k)
                    h = out[0] if isinstance(out, tuple) else out
                    h2 = h + _delta.to(h.dtype)
                    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

                layer.forward = fn
                texts = generate_batch(enc_base, base_plen, do_sample=False)
                layer.forward = orig_forward

                cell = summarize_texts(texts)
                out_payload["results"][arm][f"L{li}_c{c}"] = cell
                print(
                    f"[{arm_group}:{arm}] L{li:2d} c={c:<4} | "
                    f"neu clean_narr={cell['neutral']['mean_clean_narrative']:.3f} "
                    f"rep4={cell['neutral']['mean_rep4_rate']:.2f} "
                    f"collapse={cell['neutral']['collapse_rate']:.2f} | "
                    f"fac clean_narr={cell['factual']['mean_clean_narrative']:.3f}",
                    flush=True,
                )

        # Also check best (layer, c) under sampled decoding for story arm
        if arm == "story":
            best_key = max(
                out_payload["results"]["story"].keys(),
                key=lambda k: out_payload["results"]["story"][k]["neutral"]["mean_clean_narrative"],
            )
            m = re.match(r"L(\d+)_c(.+)", best_key)
            b_li, b_c = int(m.group(1)), float(m.group(2))
            v_unit = torch.from_numpy(z[f"story_{b_li}"]).to("cuda:0", dtype=torch.bfloat16)
            mu_l = float(z[f"mu_{b_li}"])
            layer = model.model.layers[b_li]
            orig_forward = layer.forward
            delta = (b_c * mu_l) * v_unit

            def fn_best(*a, _orig=orig_forward, _delta=delta, **k):
                out = _orig(*a, **k)
                h = out[0] if isinstance(out, tuple) else out
                h2 = h + _delta.to(h.dtype)
                return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

            layer.forward = fn_best
            out_payload["best_story_sampled"] = {
                "key": best_key,
                **summarize_texts(generate_batch(enc_base, base_plen, do_sample=True)),
            }
            layer.forward = orig_forward

    out_payload["elapsed_seconds"] = round(time.time() - t0, 1)
    out_payload["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out_file = OUT / f"exp_val_worker_{arm_group}.json"
    out_file.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{arm_group}] DONE in {out_payload['elapsed_seconds']}s, peak VRAM={out_payload['peak_vram_gib']} GiB", flush=True)


class OwnedJob:
    """Windows Job Object with KILL_ON_JOB_CLOSE so child GPU processes never orphan."""

    def __init__(self) -> None:
        self.handle = None
        if os.name == "nt":
            k32 = ctypes.windll.kernel32
            self.handle = k32.CreateJobObjectW(None, None)
            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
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
            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(f, ctypes.c_uint64) for f in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))

    def assign(self, proc: subprocess.Popen) -> None:
        if self.handle:
            ctypes.windll.kernel32.AssignProcessToJobObject(self.handle, int(proc._handle))

    def close(self) -> None:
        if self.handle:
            ctypes.windll.kernel32.CloseHandle(self.handle)
            self.handle = None


def make_gpu_env(gpu_id: int) -> dict[str, str]:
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
        print("=== Phase A: Extraction + Geometry (GPU 0, cap 13.6 GiB) ===", flush=True)
        p_ext = subprocess.Popen([py, script, "--mode", "extract", "--vram-cap", "13.6"], env=make_gpu_env(0))
        job.assign(p_ext)
        rc = p_ext.wait()
        if rc != 0:
            raise SystemExit(f"Extraction failed with rc={rc}")

        print("\n=== Phase B: Parallel Dual-GPU Controlled Sweep (GPU 0: Story+Baselines, GPU 1: Random+Shuffled) ===", flush=True)
        p0 = subprocess.Popen([py, script, "--mode", "worker", "--arm-group", "primary", "--vram-cap", "13.6"], env=make_gpu_env(0))
        p1 = subprocess.Popen([py, script, "--mode", "worker", "--arm-group", "controls", "--vram-cap", "13.2"], env=make_gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Workers failed: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    # Merge into unified report
    geom = json.loads((OUT / "exp_val_geometry.json").read_text(encoding="utf-8"))
    w0 = json.loads((OUT / "exp_val_worker_primary.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT / "exp_val_worker_controls.json").read_text(encoding="utf-8"))
    merged = {
        "experiment": "exp_dual_gpu_validation_qwen3_06b",
        "model": MODEL,
        "layers": LAYERS,
        "coeffs": COEFFS,
        "total_wall_seconds": round(time.time() - t0, 1),
        "gpu0_peak_vram_gib": w0["peak_vram_gib"],
        "gpu1_peak_vram_gib": w1["peak_vram_gib"],
        "geometry": geom,
        "baselines": w0["baselines"],
        "best_story_sampled": w0["best_story_sampled"],
        "arms": {
            "story": w0["results"]["story"],
            "random": w1["results"]["random"],
            "shuffled": w1["results"]["shuffled"],
        },
    }
    final_path = OUT / "exp_val_dual_gpu_qwen3_06b.json"
    final_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp comparison table
    print("\n" + "=" * 78)
    print(f"DUAL-GPU VALIDATION COMPLETE in {merged['total_wall_seconds']}s "
          f"(VRAM GPU0={merged['gpu0_peak_vram_gib']} GiB, GPU1={merged['gpu1_peak_vram_gib']} GiB)")
    print("=" * 78)
    print("\n--- Baselines (Neutral prompts) ---")
    for k, v in merged["baselines"].items():
        n = v["neutral"]
        f = v["factual"]
        print(f"  {k:<18} | neu clean_narr={n['mean_clean_narrative']:.3f} (collapse={n['collapse_rate']:.2f}, rep4={n['mean_rep4_rate']:.2f}) | fac clean_narr={f['mean_clean_narrative']:.3f}")

    print("\n--- Best (Layer, c) per Arm on Neutral Prompts (Greedy) ---")
    for arm in ["story", "random", "shuffled"]:
        best_k = max(merged["arms"][arm].keys(), key=lambda k: merged["arms"][arm][k]["neutral"]["mean_clean_narrative"])
        n = merged["arms"][arm][best_k]["neutral"]
        f = merged["arms"][arm][best_k]["factual"]
        print(f"  {arm:<10} best={best_k:<10} | neu clean_narr={n['mean_clean_narrative']:.3f} (collapse={n['collapse_rate']:.2f}, rep4={n['mean_rep4_rate']:.2f}) | fac clean_narr={f['mean_clean_narrative']:.3f}")

    bs = merged["best_story_sampled"]
    print(f"  story(smp) {bs['key']:<10} | neu clean_narr={bs['neutral']['mean_clean_narrative']:.3f} (collapse={bs['neutral']['collapse_rate']:.2f}, rep4={bs['neutral']['mean_rep4_rate']:.2f}) | fac clean_narr={bs['factual']['mean_clean_narrative']:.3f}")
    print(f"\nSaved -> {final_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["supervisor", "extract", "worker"], default="supervisor")
    ap.add_argument("--arm-group", choices=["primary", "controls"], default="primary")
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.mode == "supervisor":
        run_supervisor()
    elif args.mode == "extract":
        run_extract(args.vram_cap)
    else:
        run_worker(args.arm_group, args.vram_cap)


if __name__ == "__main__":
    main()
