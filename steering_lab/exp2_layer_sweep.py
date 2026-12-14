"""Steering lab experiment 2: which layer steers a concept best?

Tests the EMNLP-2025 'linear steerability emergence' claim on a tiny model:
extracts contrastive mean-difference vectors at 7 layers, then sweeps
{layer x alpha} on held-out test prompts and reports story-vocab rate.

CPU-only, Qwen3-0.6B from local HF cache. Output: results/exp2_*.json
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL = "Qwen/Qwen3-0.6B"
LAYERS = [4, 8, 12, 16, 20, 24, 26]
ALPHAS = [0.0, 4.0, 8.0]
GEN_EXTRACT = 24
GEN_TEST = 64
TEST_PROMPTS = 6  # first six of exp1's set are reused below

STORY_VOCAB = {
    "said", "whispered", "smiled", "nodded", "eyes", "face", "felt", "walked",
    "turned", "looked", "voice", "room", "night", "hand", "hair", "stood",
    "quiet", "dark", "moment", "breath", "heart", "stared", "sighed", "paused",
}
POS_PROMPTS = [
    "The old lighthouse keeper climbed the spiral stairs for the hundredth time that night. When he reached the top,",
    "Maya had never seen the desert bloom like this. She knelt beside the strange flowers and thought,",
    "The letter arrived three days after the funeral. Marcus opened it with hands that",
    "Somewhere below deck, something was moving. The sailor whispered to his",
    "She recognized the song immediately. It was the one her mother used to",
    "The city slept, but the neon signs kept watch. In a booth at the back of the diner, a stranger waited",
    "Rain hammered the tin roof. The detective poured two whiskeys, one for the chair across from",
    "The horse sensed it before she did. He reared, refusing to take the final",
    "In the morning, they found the garden untouched, every flower turned toward the",
    "He had written the confession a dozen times, but this version was the first that",
    "The old woman at the market knew everything about everyone. Today she leaned in and",
    "Their boat had not appeared on any radar for three days. On the fourth morning, the coast guard",
]
NEG_PROMPTS = [
    "The following is a factual summary of the water cycle. Water evaporates from oceans and lakes because",
    "Step 1: Preheat the oven to 180 degrees. Step 2: Mix the flour, sugar, and butter until",
    "The quick summary of photosynthesis is that plants convert light energy into chemical energy. This process",
    "According to the report, quarterly revenue increased by 12 percent. The main drivers of this growth were",
    "To solve the equation 2x + 5 = 17, first subtract 5 from both sides to obtain",
    "The history of the internet began with ARPANET, a network funded by. Its first",
    "The Python function for computing a factorial should handle the base case by",
    "In macroeconomics, inflation is defined as the rate at which general price levels",
    "The meeting agenda for next week includes three items: the budget review, the hiring plan, and",
    "Gravity is the physical force that attracts two objects with mass toward each other. Its strength",
    "The documentation for this API explains how to authenticate requests using. Clients must",
    "The human circulatory system moves blood through the body. The heart pumps blood into",
]
TEST_PROMPTS = [
    "Write the next sentence of a story. The door creaked open and she noticed that",
    "Continue this text naturally: After the storm passed, the village was",
    "Write a short continuation: He placed the key on the table and said,",
    "The following is a story about a dog waiting at the train station. Every afternoon, it sat beside the",
    "Complete the paragraph: The map had one landmark missing, exactly where the",
    "Write the next line of dialogue in a scene between two old friends reuniting: 'I never thought",
]


def gen_ids(model, tok, prompt: str, n: int) -> list[int]:
    ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
    for _ in range(n):
        out = model(input_ids=torch.tensor([ids]))
        ids.append(out.logits[0, -1].argmax(dim=-1).item())
    return ids


def story_rate(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in STORY_VOCAB for w in words) / max(len(words), 1)


def main() -> None:
    t0 = time.time()
    print(f"loading {MODEL}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model.eval()
    model.gradient_checkpointing_disable()

    captured: dict[int, list] = {l: [] for l in LAYERS}
    hooks = []
    for li in LAYERS:
        def mk(i):
            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[i].append(h[0, -1].detach().float().cpu())
            return hook
        hooks.append(model.model.layers[li].register_forward_hook(mk(li)))

    print("extracting...", flush=True)
    pos, neg = {l: [] for l in LAYERS}, {l: [] for l in LAYERS}
    for prompt in POS_PROMPTS:
        for l in LAYERS:
            captured[l] = []
        gen_ids(model, tok, prompt, GEN_EXTRACT)
        for l in LAYERS:
            if captured[l]:
                pos[l].append(captured[l][-1])
    for prompt in NEG_PROMPTS:
        for l in LAYERS:
            captured[l] = []
        gen_ids(model, tok, prompt, GEN_EXTRACT)
        for l in LAYERS:
            if captured[l]:
                neg[l].append(captured[l][-1])
    for h in hooks:
        h.remove()

    vecs, anchors, diag = {}, {}, {}
    for l in LAYERS:
        p = torch.stack(pos[l]).mean(0)
        n = torch.stack(neg[l]).mean(0)
        vecs[l] = p - n
        anchors[l] = p.norm().item()
        diag[l] = {
            "norm_v": round(vecs[l].norm().item(), 3),
            "anchor": round(anchors[l], 2),
            "cos_pos_neg": round(torch.nn.functional.cosine_similarity(p, n, dim=0).item(), 3),
        }
        print(f"  layer {l}: {diag[l]}", flush=True)

    print("sweeping layers x alphas...", flush=True)
    grid = {}
    for li in LAYERS:
        v = vecs[li] / vecs[li].norm() * anchors[li]
        layer = model.model.layers[li]
        orig_forward = layer.forward

        def steered_forward(alpha: float, v=v, orig_forward=orig_forward):
            if alpha == 0.0:
                return orig_forward
            def fn(*a, **k):
                out = orig_forward(*a, **k)
                h = out[0] if isinstance(out, tuple) else out
                delta = alpha * v.to(h.dtype)
                if isinstance(out, tuple):
                    return (h + delta,) + tuple(out[1:])
                return h + delta
            return fn

        for alpha in ALPHAS:
            layer.forward = steered_forward(alpha)
            rates, samples = [], []
            for prompt in TEST_PROMPTS:
                ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
                base = len(ids)
                for _ in range(GEN_TEST):
                    out = model(input_ids=torch.tensor([ids]))
                    ids.append(out.logits[0, -1].argmax(dim=-1).item())
                text = tok.decode(ids[base:], skip_special_tokens=True)
                rates.append(story_rate(text))
                if alpha == ALPHAS[-1]:
                    samples.append({"prompt": prompt, "text": text[:300]})
            layer.forward = orig_forward
            grid[f"{li}_{alpha}"] = {
                "mean_story_rate": round(float(np.mean(rates)), 3),
                "per_prompt": [round(r, 3) for r in rates],
            }
            if alpha == ALPHAS[-1]:
                grid[f"{li}_{alpha}"]["samples"] = samples
            print(f"  layer {li} alpha {alpha}: {np.mean(rates):.3f}", flush=True)

    results = {
        "model": MODEL, "layers": LAYERS, "alphas": ALPHAS,
        "diagnostics": diag, "grid": grid,
        "total_seconds": round(time.time() - t0, 1),
    }
    out_path = OUT / "exp2_qwen3_06b_layer_sweep.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== best layer per alpha ===")
    for alpha in ALPHAS:
        best = max(LAYERS, key=lambda l: grid[f"{l}_{alpha}"]["mean_story_rate"])
        print(f"  alpha={alpha}: layer {best} ({grid[f'{best}_{alpha}']['mean_story_rate']})")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()