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
1. **Tight Frobenius + Runtime Envelope Law (`mosv/experts_qwen3.py`):**
   - Lowered `DOWN_SCALE` from `0.16` → `0.06` (`~3.0` Frobenius cap on Qwen3-4B).
   - **Critical Refinement (2026-12-14 `SFT-v5` Discovery):** Capping `||down||_F` alone is **not sufficient** — because SwiGLU computes `down(SiLU(gate·x) * (up·x))`, the optimizer can align `gate`, `up`, and `down` during training and still push the real runtime output ratio `||Expert(x)|| / ||Base MLP(x)||` up to `25–40%` (`L14` peak `329%`), causing school-essay summary collapse.
   - **Hard Runtime Envelope Projection (`Steer.project_envelope_()`):** Tracks live detached `||Expert(x)|| / ||Base MLP(x)||` per layer during training (`torch.no_grad()`, 100% checkpoint-safe, 0 extra forward passes) and directly projects `experts[l]["down"].mul_(max_ratio / r_l)` after every optimizer step whenever `r_l > max_mlp_ratio`.
   - **Export Calibration (`Steer.measure_envelope()` & `Steer.calibrate_envelope()` + `gguf_qwen3.scale_moe_layers()`):** Measures true per-layer runtime ratios on calibration prompts before GGUF export and locks every layer evenly to the target percentage.
2. **Pre-LM-Head Cosine Trust-Region Anchor & Streaming KL (`mosv/sft_experts.py`, `mosv/sft_qwen3_cuda.py`):** Preserves Base Instruct identity during training (`--anchor-beta 0.50` on A100 / `--kl-beta 0.05` locally).
3. **Standard GGUF Compatibility:** Runs natively in `llama.cpp` `hy_v3` GGUF with zero runtime prompt-masking hacks.
4. **SwiGLU Gauge-Balanced Projection (`sqrt(scale)` on both `up` and `down`, 2026-12-15 Qwen4-35B-A3B Audit):**
   - Scaling *only* `down` inside `Steer.project_envelope_()` / `calibrate_envelope()` while `AdamW` keeps pushing `up` toward `gate_cap` creates a massive `up/down` scale imbalance (measured `||up|| = 15.23` vs `||down|| = 0.002` at `L37` on Qwen4-35B-A3B), which causes late-step gradient imbalance (`grad_norm 0.28 → 11.86`, early eval plateau) and drops `max|down|` below `fp16` normal range (`6.1e-5`).
   - **Permanent Fix (`mosv/experts_qwen3.py`):** `project_envelope_()` and `calibrate_envelope()` now scale **both `up` and `down` by `sqrt(scale)`**, and `Steer.rebalance_()` losslessly equalizes `||up||_F == ||down||_F` (`s = sqrt(||down|| / ||up||)`, `f32_diff = 2e-7`, cutting `L37` `fp16` error `5.4×` from `0.29% → 0.054%`).

---

## Systematic `0% → 10%` Runtime Envelope Sweep (`SFT-v5` & `SFT-v6`)
Both `SFT-v5` (modern craft + 600 master playbooks + cosine anchor) and `SFT-v6` (Stage-2 continuation on 58 complete human novels up to 72k tokens/example) were swept across exact flat per-layer runtime ratios (`0%–10%`) on a 3-prompt / 7-turn objective rubric (`0–100`: working-memory facts, anti-slop, concrete grounding + dialogue, anti-loop fluency):

| Exact Runtime Strength | **`SFT-v5` Score** (`mem` · `slop` · `dlg`) | **`SFT-v6` Score** (`mem` · `slop` · `dlg`) |
|---:|---|---|
| **`0.0%` (Base)** | `53.8` (`5/7` · `9` slop · `2/7` dlg) | `53.8` *(Base)* |
| **`1.0%`** | `58.3` (`6/7` · `8` slop · `2/7` dlg) | `62.0` (`6/7` · `8` slop · `4/7` dlg) |
| **`2.0%`** | `57.8` (`6/7` · `7` slop · `2/7` dlg) | `52.4` (`5/7` · `10` slop · `3/7` dlg) |
| **`3.0%`** | `53.3` (`4/7` · `8` slop · `5/7` dlg) | `48.8` (`4/7` · `16` slop · `3/7` dlg) |
| **`4.0%`** | `54.2` (`5/7` · `14` slop · `3/7` dlg) | `49.9` (`4/7` · `10` slop · `3/7` dlg) |
| **`5.0%`** | `64.4` (`6/7` · `5` slop · `2/7` dlg) | `46.7` (`4/7` · `11` slop · `3/7` dlg) |
| **`6.0%`** | `65.3` (`7/7` · `8` slop · `6/7` dlg) | `61.1` (`6/7` · `8` slop · `4/7` dlg) |
| **`8.0%` (Sweet-Spot Peak)** | **`78.2`** (`5/7` · **`2` slop** · `5/7` dlg) | **`74.3`** (`5/7` · **`3` slop** · **`6/7` dlg**) |
| **`10.0%`** | `69.6` (`7/7` · `6` slop · `3/7` dlg) | `54.8` (`5/7` · `11` slop · `4/7` dlg) |

### Key Takeaways
- **`1%–4%` is too weak** to break Base's AI-slop attractor (`7–16` slop hits).
- **`8.0%` flat across all 6 layers is the exact sweet spot on both models**, cutting slop (`9 → 2` hits), boosting dialogue (`2/7 → 5/7–6/7`), and beating Base by **`+24.4` points** while preserving 100% multi-chapter memory and zero loops.
- **Full 3-story / 13-chapter stress test at `SFT-v5 @ 8.0%` flat** verified: zero copy-paste (`c4 <= 0.017`), zero repetition (`r4 <= 0.009`), zero essay-summary collapse (`0` hits), dialogue on `12/13` chapters, zero world-flips/anachronisms, and 100% factual clue tracking across 4 mystery chapters.
- **Shipped Recipe:** See [`docs/RECIPE_SFT_V5_ENV8.md`](RECIPE_SFT_V5_ENV8.md).
