---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - gguf
  - llama.cpp
  - steering-vectors
  - mixture-of-experts
  - mosv
  - qwen3
pipeline_tag: text-generation
language:
  - en
---

# MoSV-Qwen3-4B v6.0.1

**Qwen3-4B-Instruct-2507 with two small steering experts that teach it how to answer debugging and system-design
questions, without being told.** One GGUF that stock llama.cpp and LM Studio run. Research release.

Part of **MoSV (Mixture of Steering Vectors)**: the base model stays frozen; small experts at three layers (9, 18,
27) are picked per token by a router, or "none", in which case the model answers as plain Qwen.
Code, method and design bible: [GitHub](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors) ·
other models: [MoSV collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb).

## What the experts do

| Topic | Behavior taught |
|---|---|
| **Debugging** (bug reports, no code) | Starts from what the report shows, gives the likely cause first and ties each cause to a clue, says how to confirm it, invents fewer class and file names, keeps the fix conditional |
| **System design** (real design questions and architecture decisions) | States the need and the facts given, compares 2-3 realistic options, ties each trade-off to those facts, recommends the simplest that fits, names the main risk and the sign to change |

Everything else is routed to "none" and answered as plain Qwen.

## Results

Test prompts set aside before any training, plain prompts (no instructions), answered by this GGUF in llama.cpp
with Qwen's recommended sampling, each answer judged alone by Claude Haiku with four yes/no behavior checks and a
correctness check.

| Topic | Prompts | Behavior, base → MoSV | MoSV better on | Correctness, base → MoSV | Answer tokens |
|---|---|---|---|---|---|
| **Debugging** | 43 | 0.11 → **0.63** | **97.7%** of prompts | 1.00 → 1.00 | 1,438 → 839 |
| **System design** | 60 | 0.41 → **0.68** | **79.2%** | 0.70 → 0.78 | 1,772 → 1,042 |
| Explanation (not trained) | 43 | 0.26 → 0.23 | 41.9% | 0.58 → 0.77 | 734 → 713 |
| Teaching (not trained) | 43 | 0.80 → 0.81 | 50.0% | 0.47 → 0.40 | 942 → 923 |
| Story (not trained) | 43 | 0.35 → 0.40 | 54.7% | 0.93 → 0.93 | 1,045 → 1,002 |
| Email (not trained) | 43 | 0.50 → 0.44 | 41.9% | 0.98 → 0.98 | 456 → 441 |

Answers on the trained topics are about 40% shorter. On untrained topics the changes are within noise (one prompt
moves a 43-prompt score by 0.023). For comparison, MoSV-Gemma-4-12B v6.0.1 on the same 43 debugging prompts:
0.17 → 0.44, better on 81%.

**Read every answer:** [qwen4b_test_answers.pdf](qwen4b_test_answers.pdf) shows all 103 test prompts of the two
trained topics with the base and MoSV answers side by side, in full, with each check's verdict.

## Use

```
llama-server -m MoSV-Qwen3-4B-v6.0.1-Q8_0.gguf -ngl 99 -fa on --jinja
```

Sampling: temperature 0.7, top_k 20, top_p 0.8, min_p 0 (Qwen's own). In LM Studio, load it as any GGUF. The file
uses llama.cpp's `hy_v3` architecture (a dense model with MoE layers), which recent llama.cpp builds and LM Studio
support.

## How it was made

1. **Headroom gate:** plain vs "told" answers (Qwen given the topic's rules) on 60 dev prompts per topic; debugging
   0.13 → 0.59, system design 0.40 → 0.74, checker agreeing with itself 96% / 94%.
2. **Tell, check, keep:** 300 train prompts per topic, 1 plain + 2 told answers each, written by the same Q8_0 GGUF
   in llama.cpp. A told answer was kept only if it finished, passed the correctness guard, passed at least 3 of 4
   behavior checks and beat the plain answer: 174 debugging and 213 system-design answers kept.
3. **Train:** supervised cross-entropy on the kept answers with the plain prompt as input; base frozen, 69 steps,
   14 minutes on one RX 9070 XT. Held-out loss 1.094 → 0.466 (Qwen told: 0.442).
4. **Router:** linear, per expert layer, fitted on the base model's hidden states: 98.0 / 98.8 / 98.2% held-out
   accuracy.
5. Checkpoint picked on dev, test run once.

Data: debugging prompts are bug reports from the MoSV v6 set; system-design prompts are 842 real questions from
Software Engineering Stack Exchange and the context of real architecture decision records, each filtered twice by
Claude Haiku.

## Limits

- Judged by one model (Claude Haiku), yes/no per check.
- Debugging: "separates what the report states from guesses" stays weak, also when Qwen is told the rules.
- English only. Not for production use.

## License

Base weights: Qwen3-4B-Instruct-2507, Apache-2.0. MoSV experts and router: MIT.
