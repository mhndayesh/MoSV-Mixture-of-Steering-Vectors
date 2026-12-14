---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - mosv
  - steering-vectors
  - moe
  - gguf
  - llama.cpp
  - creative-writing
---

# MoSV-Story-Writer-SFT-v5-Env8 (`Qwen3-4B-Instruct-2507`)

**Token-routed `6 × 256` Mixture of Steering Vectors (`11.80M` / `0.29%` trainable expert params + `30.7K` router params) calibrated to an exact flat `8.0%` runtime MLP steering envelope — shipped as a single native `llama.cpp` `hy_v3` `Q8_0` GGUF (`4.33 GB`).**

- **Base Model:** `Qwen/Qwen3-4B-Instruct-2507` (100% frozen)
- **Steer Layers:** Self-settled `[14, 17, 21, 29, 32, 34]` (`ff = 256`, `['none', 'story']`, `top_k = 1`)
- **Locked Runtime Envelope (`||Expert(x)|| / ||Base MLP(x)||`):**
  `L14: 8.00%` · `L17: 8.20%` · `L21: 8.57%` · `L29: 8.21%` · `L32: 8.28%` · `L34: 8.22%` (`p95 <= 29.9%`)
- **Paper & Full Recipe:** [`paper/mosv.md`](../../paper/mosv.md) · [`docs/RECIPE_SFT_V5_ENV8.md`](../../docs/RECIPE_SFT_V5_ENV8.md)

## Verified Benchmark Results
- **Systematic `0% → 10%` Sweep (`3` prompts / `7` turns, `0–100` objective rubric):**
  - Base `Qwen3-4B` (`0%`): `53.8 / 100` (`9` AI-slop hits, `2/7` dialogue turns)
  - **`SFT-v5-Env8` (`8.0%` flat):** **`78.2 / 100` (`+24.4` over Base, `2` slop hits, `5/7` dialogue turns, `0` essay collapse, `copy4 = 0.016`, `rep4 = 0.005`)**
- **3-Story / 13-Chapter Full Stress Test (`450` tokens/turn):**
  - Zero inter-chapter copy-paste (`copy4 <= 0.017`), zero repetition (`rep4 <= 0.009`), dialogue on `12/13` chapters, zero world-flips/anachronisms, and 100% factual clue continuity across a 4-chapter mystery.

## Recommended Inference Settings (`llama.cpp` / LM Studio)
- `temperature = 0.75`
- `top_k = 15`
- `top_p = 0.95`
- `repeat_penalty = 1.05`
