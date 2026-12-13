"""exp1b: dose-response steering sweep with EPFL-style norm calibration.

exp1 (results/exp1_qwen3_06b_contrastive_steering.json) used
delta = alpha * (v/||v|| * anchor_norm) with alpha in {2, 4, 8}.
Since the anchor norm at layer 16 is ~50, that added 2-8x the full
activation norm at every position -> the model collapsed into repetition
loops ("yet yet yet...", "nnnnnn...") and story_rate went to 0.

This rerun:
  - loads the saved vectors from exp1's npz (no re-extraction),
  - sweeps calibrated coefficients c in {0, 0.25, 0.5, 0.75, 1.0, 1.5}
    (EPFL formula: h <- h + c * mu_l * v/||v||, mu_l = anchor norm),
  - adds two degeneration guards next to story_vocab_rate:
      distinct2  = unique bigrams / total bigrams  (lexical diversity)
      max_run    = longest run of one repeated token (degeneration)
  - 64 generated tokens per cell to keep CPU time bounded (~45 min).

Interpretation goal: find the dose range where story behavior rises
WITHOUT degeneration -- the AxBench-style alpha-degradation curve,
but on the calibrated axis.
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
STORY_VOCAB = {
    "said", "whispered", "smiled", "nodded", "eyes", "face", "felt", "walked",
    "turned", "looked", "voice", "room", "night", "hand", "hair", "stood",
    "quiet", "dark", "moment", "breath", "heart", "stared", "sighed", "paused",
}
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
COEFFS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
GEN_TOKENS = 64


def metrics(text: str) -> dict:
    words = re.findall(r"[a-z']+", text.lower())
    story_rate = sum(w in STORY_VOCAB for w in words) / max(len(words), 1)
    # distinct-2
    bigrams = [tuple(words[i:i + 2]) for i in range(len(words) - 1)]
    distinct2 = len(set(bigrams)) / max(len(bigrams), 1)
    # longest run of a single repeated token
    ids = text.lower().split()
    max_run, run, prev = 1, 1, ids[0] if ids else ""
    for w in ids[1:]:
        run = run + 1 if w == prev else 1
        max_run = max(max_run, run)
        prev = w
    return {"story_vocab_rate": round(story_rate, 3),
            "distinct2": round(distinct2, 3),
            "max_repetition_run": max_run}


def main() -> None:
    t0 = time.time()
    z = np.load(OUT / "exp1_vectors_qwen3_06b.npz")
    L = 16
    layer_order = [8, 12, 16, 20, 24]  # must match exp1's LAYERS (npz key order)
    v = torch.from_numpy(z[f"v{L}"]).float()
    anchor = float(z["anchors"][layer_order.index(L)])
    vhat = v / v.norm() * anchor  # EPFL scale: unit dir * mu_l
    print(f"layer {L}: |v|={v.norm():.2f} anchor(mu_l)={anchor:.2f}", flush=True)

    print(f"loading {MODEL} (CPU, bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model.eval()
    model.gradient_checkpointing_disable()
    print(f"loaded in {time.time()-t0:.0f}s", flush=True)

    # monkey-patch steering (transformers v5: return-value hooks break tuples)
    layer = model.model.layers[L]
    orig_forward = layer.forward

    def steered_forward(c: float):
        if c == 0.0:
            return orig_forward
        def fn(*a, **k):
            out = orig_forward(*a, **k)
            h = out[0] if isinstance(out, tuple) else out
            delta = (c * vhat).to(h.dtype)
            if isinstance(out, tuple):
                return (h + delta,) + tuple(out[1:])
            return h + delta
        return fn

    results = {"experiment": "exp1b_dose_response", "model": MODEL, "layer": L,
               "anchor_mu_l": anchor, "coeffs": COEFFS, "gen_tokens": GEN_TOKENS,
               "note": "exp1 alphas {2,4,8} on the EPFL-scaled vector were 2-8x the "
                       "activation norm and collapsed generation; this sweep uses "
                       "calibrated fractions c of mu_l.",
               "sweep": []}

    for prompt in TEST_PROMPTS:
        row = {"prompt": prompt, "outputs": {}}
        for c in COEFFS:
            layer.forward = steered_forward(c)
            ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
            base_len = len(ids)
            for _ in range(GEN_TOKENS):
                out = model(input_ids=torch.tensor([ids]))
                ids.append(out.logits[0, -1].argmax(dim=-1).item())
            layer.forward = orig_forward
            text = tok.decode(ids[base_len:], skip_special_tokens=True)
            row["outputs"][str(c)] = {"text": text, **metrics(text)}
            print(f"  c={c}: story={row['outputs'][str(c)]['story_vocab_rate']:.3f} "
                  f"distinct2={row['outputs'][str(c)]['distinct2']:.3f} "
                  f"run={row['outputs'][str(c)]['max_repetition_run']} | {text[:60]!r}", flush=True)
        results["sweep"].append(row)
        results["total_seconds"] = round(time.time() - t0, 1)
        (OUT / "exp1b_dose_response.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False))

    print("\n=== summary (mean over 8 prompts, layer 16) ===", flush=True)
    for c in COEFFS:
        ms = [metrics(r["outputs"][str(c)]["text"]) for r in results["sweep"]]
        print(f"  c={c}: story={np.mean([m['story_vocab_rate'] for m in ms]):.3f} "
              f"distinct2={np.mean([m['distinct2'] for m in ms]):.3f} "
              f"max_run={max(m['max_repetition_run'] for m in ms)}", flush=True)

    results["total_seconds"] = round(time.time() - t0, 1)
    (OUT / "exp1b_dose_response.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {OUT / 'exp1b_dose_response.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()