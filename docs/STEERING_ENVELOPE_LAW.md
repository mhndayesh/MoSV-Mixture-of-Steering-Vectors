# Universal MoSV Steering Envelope Law (2026-12-14)

## Discovery: Why Unconstrained Experts Weaken Instruction Identity
During multi-turn chapter evaluation of `SFT-v4-R3` (`6×256` self-settled `[14, 17, 21, 29, 32, 34]`), we observed a failure mode that applies to **every** MoSV expert (story, code, math, reasoning) — not just creative writing:
- Under the original `DOWN_SCALE = 0.16` Frobenius cap and pure cross-entropy SFT (`kl_beta = 0`), the trained experts grew to **`22%–39%` average / `55%–140%` peak** of the Base MLP norm (`||Expert|| / ||Base MLP||`), almost purely orthogonal (`cos ≈ -0.03 .. +0.02`):

| Layer | `\|\|Base MLP\|\|` | `\|\|Expert\|\|` (`dial=1.0`) | Avg Ratio | Peak Ratio | Cosine vs Base MLP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L14** | 16.58 | 5.68 | 38.9% | 121.7% | `+0.018` |
| **L17** | 13.62 | 4.25 | 29.0% | 140.2% | `-0.023` |
| **L21** | 18.91 | 4.38 | 22.4% | 59.7% | `-0.031` |
| **L29** | 53.76 | 21.53 | 38.5% | 131.1% | `-0.022` |
| **L32** | 77.83 | 17.49 | 22.8% | 78.7% | `-0.016` |
| **L34** | 202.95 | 44.99 | 26.9% | 55.3% | `+0.018` |

When 6 stacked layers inject `>20%` orthogonal perturbations into **prompt and conversation-history KV caches**, later attention heads read smeared instruction representations — causing **verbatim multi-turn copy-paste loops (`4g_copy = 1.000`)** and weakened instruction following.

---

## Controlled 3-Condition Multi-Turn Diagnostic (4 Turns)
Tested on the exact same `SFT-v4-R3` checkpoint across a 4-turn novel-writing prompt (`Premise → Ch 1 → Ch 2 → Ch 3`):

| Condition | Turn 1 (`hab`) | Turn 2 (`hab` \| copy) | Turn 3 (`hab` \| copy) | Turn 4 (`hab` \| copy) | Mean `hab` ↓ | Max Copy ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: `mid=0.60, late=0.35`** *(~23% avg / 84% peak MLP)* | `0.00` | `0.00` \| **`1.000`** | `0.40` \| `0.003` | `1.67` \| `0.000` | `0.52` | **`1.000`** |
| **B: Generation-only** *(prompt KV untouched)* | `1.01` | `1.84` \| `0.011` | `0.54` \| `0.016` | `1.60` \| `0.017` | `1.25` | `0.017` |
| **C: Gentle `~12%` MLP ratio** *(`[0.30, 0.35, 0.40 \| 0.25, 0.35, 0.25]`)* | **`0.02`** | **`0.12`** \| **`0.006`** | **`0.74`** \| **`0.000`** | **`0.27`** \| **`0.006`** | **`0.29`** | **`0.006`** |

---

## Permanent Engineering Fixes (For All Future Experts)
1. **Tight `10–15%` MLP Steering Envelope (`mosv/experts_qwen3.py`):** Lowered `DOWN_SCALE` from `0.16` → **`0.06`** (`~3.0` Frobenius cap on Qwen3-4B) so every future expert natively trains inside the `10–15%` `||Expert|| / ||Base MLP||` sweet spot at `dial = 1.0`.
2. **Streaming KL Anchor (`mosv/sft_experts.py`):** Added `--kl-beta` (`KL(p_steered || p_base)` computed per `chunk_size=128` tokens in `O(chunk * V)` VRAM, recommended `--kl-beta 0.05`) and `--down-scale` override so experts learn to cooperate with Base Instruct instead of overwriting it.
3. **Standard GGUF Compatibility:** Condition C runs natively in `llama.cpp` GGUF with zero runtime prompt-masking hacks.
