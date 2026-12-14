"""Steering lab experiment 1: contrastive mean-difference steering on Qwen3-0.6B.

Reproduces the core RepE / deepsteer loop end-to-end on this machine:
  1. collect activations on contrastive prompt pairs (story-style vs neutral),
  2. v_layer = mean(acts_positive) - mean(acts_negative) per layer,
  3. steer generation with h <- h + alpha * v/||v|| * mean_norm(layer),
  4. measure behavior change (story-vocabulary rate) + show samples.

CPU-only, no GPU needed. Model comes from the local HF cache (Qwen/Qwen3-0.6B).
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
LAYERS = [8, 12, 16, 20, 24]          # probe layers (Qwen3-0.6B has 28)
GEN_TOKENS_EXTRACT = 24               # tokens generated per extraction prompt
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
    "Continue: The machine hummed softly in the dark laboratory. Dr. Reyes reached out and",
    "A fairy tale continuation: In the kingdom beyond the seven hills, the youngest princess discovered that",
]


def gen_ids(model, tok, prompt: str, n: int) -> list[int]:
    ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
    for _ in range(n):
        out = model(input_ids=torch.tensor([ids]))
        nxt = out.logits[0, -1].argmax(dim=-1).item()
        ids.append(nxt)
    return ids


def main() -> None:
    t0 = time.time()
    print(f"loading {MODEL} (CPU, bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model.eval()
    model.gradient_checkpointing_disable()
    n_layers = model.config.num_hidden_layers
    print(f"loaded in {time.time()-t0:.0f}s, {n_layers} layers", flush=True)

    # --- activation capture hooks ---
    captured: dict[int, list[torch.Tensor]] = {l: [] for l in LAYERS}
    hooks = []
    for li in LAYERS:
        def mk(i):
            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[i].append(h[0, -1].detach().float().cpu())  # last generated token state
            return hook
        hooks.append(model.model.layers[li].register_forward_hook(mk(li)))

    # --- 1. extraction: contrastive continuations ---
    print("extracting contrastive activations...", flush=True)
    pos_states, neg_states = {l: [] for l in LAYERS}, {l: [] for l in LAYERS}
    for prompt in POS_PROMPTS:
        for l in LAYERS:
            captured[l] = []
        ids = gen_ids(model, tok, prompt, GEN_TOKENS_EXTRACT)
        for l in LAYERS:
            if captured[l]:
                pos_states[l].append(captured[l][-1])
    for prompt in NEG_PROMPTS:
        for l in LAYERS:
            captured[l] = []
        ids = gen_ids(model, tok, prompt, GEN_TOKENS_EXTRACT)
        for l in LAYERS:
            if captured[l]:
                neg_states[l].append(captured[l][-1])
    for h in hooks:
        h.remove()

    # --- 2. mean-difference vectors + norm anchors ---
    vecs, anchors = {}, {}
    for l in LAYERS:
        p = torch.stack(pos_states[l]).mean(0)
        n = torch.stack(neg_states[l]).mean(0)
        vecs[l] = (p - n)
        anchors[l] = p.norm().item()
        cos = torch.nn.functional.cosine_similarity(p, n, dim=0).item()
        print(f"  layer {l}: |v|={vecs[l].norm():.3f} anchor={anchors[l]:.2f} cos(pos,neg)={cos:.3f}", flush=True)

    # persist vectors immediately so a reboot mid-sweep doesn't lose the extraction
    np.savez(OUT / "exp1_vectors_qwen3_06b.npz",
             **{f"v{l}": vecs[l].numpy() for l in LAYERS},
             anchors=np.array([anchors[l] for l in LAYERS]))
    print(f"vectors saved -> {OUT / 'exp1_vectors_qwen3_06b.npz'}", flush=True)

    # --- 3. steering sweep ---
    print("steering sweep...", flush=True)
    alphas = [0.0, 2.0, 4.0, 8.0]
    results = {"model": MODEL, "layers": LAYERS, "alphas": alphas,
               "extraction_seconds": round(time.time() - t0, 1), "sweep": []}

    # Monkey-patch the layer forward instead of a return-value forward hook:
    # newer transformers wrap layers (gradient-checkpointing layer base) and a
    # hook-returned tuple breaks the next layer's input (tuple.dtype error).
    L = 16
    v = vecs[L] / vecs[L].norm() * anchors[L]
    layer = model.model.layers[L]
    orig_forward = layer.forward

    def steered_forward(alpha: float):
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

    for prompt in TEST_PROMPTS:
        row = {"prompt": prompt, "outputs": {}}
        for alpha in alphas:
            layer.forward = steered_forward(alpha)
            ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
            base_len = len(ids)
            for _ in range(96):
                out = model(input_ids=torch.tensor([ids]))
                ids.append(out.logits[0, -1].argmax(dim=-1).item())
            layer.forward = orig_forward
            text = tok.decode(ids[base_len:], skip_special_tokens=True)
            words = re.findall(r"[a-z']+", text.lower())
            story_rate = sum(w in STORY_VOCAB for w in words) / max(len(words), 1)
            row["outputs"][str(alpha)] = {"text": text, "story_vocab_rate": round(story_rate, 3)}
            print(f"  alpha={alpha}: story_rate={story_rate:.3f} | {text[:70]!r}", flush=True)
        results["sweep"].append(row)
        # incremental write: survive a reboot mid-sweep
        results["total_seconds"] = round(time.time() - t0, 1)
        (OUT / "exp1_qwen3_06b_contrastive_steering.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False))

    # --- 4. summarize ---
    print("\n=== summary (mean story-vocab rate by alpha, layer 16) ===", flush=True)
    for alpha in alphas:
        rates = [r["outputs"][str(alpha)]["story_vocab_rate"] for r in results["sweep"]]
        print(f"  alpha={alpha}: {np.mean(rates):.3f}")

    results["total_seconds"] = round(time.time() - t0, 1)
    out_path = OUT / "exp1_qwen3_06b_contrastive_steering.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()