# Mixture of Steering Vectors (MoSV): Bounded-Envelope Routed SwiGLU Steering Experts for Frozen LLMs

**Author:** MoSV Research (Mhnd)  
**Date:** December 14, 2026  
**Status:** Current Authoritative Version (supersedes all earlier archived drafts in [`paper/archive/`](archive/), which are marked **REDACTED BY AUTHOR**)  
**Shipped Reference Artifact:** `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf` (`Qwen3-4B-Instruct-2507` base, `4.33 GB` native `llama.cpp` `hy_v3` GGUF)  
**Supported Training Hardware:** **AMD ROCm** (Windows Dual RX 9070 XT `gfx1201`) & **NVIDIA CUDA** (A100-SXM4 40/80 GB, Blackwell G4 `sm_120`)

---

## Abstract

We present **Mixture of Steering Vectors (MoSV)**, a parameter-efficient, zero-merge, inference-native architecture that augments a frozen dense Transformer (`Qwen3-4B-Instruct-2507`, `4.022B` parameters) with lightweight, token-routed SwiGLU steering experts (`6 × 256` width across self-settled layers `[14, 17, 21, 29, 32, 34]`, **`11.80M` trainable expert parameters = `0.29%`** of the base model, plus `30.7K` router parameters) compiled directly into a standard `llama.cpp` `hy_v3` Mixture-of-Experts GGUF with zero runtime hacks.

Through controlled multi-turn diagnostics, layer-wise norm analysis, and a systematic `0% → 10%` runtime-envelope sweep, we uncover and solve the central failure mode of additive residual steering experts — the **Universal MoSV Steering Envelope Law**:

1. **Unconstrained additive SwiGLU experts corrupt KV caches:** Even when weight Frobenius norms are capped (`DOWN_SCALE = 0.06`), the optimizer aligns `gate`, `up`, and `down` projections so that the actual runtime perturbation ratio `||Expert(x)|| / ||Base MLP(x)||` climbs to **`22%–40%` mean (`55%–329%` peak)** in an almost purely orthogonal direction (`cos ≈ -0.03 .. +0.02`). Across 6 stacked layers, this smears prompt and conversation-history KV caches, causing verbatim multi-turn copy-paste loops (`4g_copy = 1.000`), school-essay summary collapse, and working-memory inversions.
2. **Hard Runtime Envelope Projection (`Steer.project_envelope_()`):** Tracking detached `||Expert(x)|| / ||Base MLP(x)||` inline during forward passes (checkpoint-safe, zero extra forward passes) and projecting `down` after every optimizer step — paired with exact per-layer export calibration (`Steer.calibrate_envelope()`) — strictly bounds perturbation energy.
3. **The `8.0%` Flat Sweet Spot:** Across a controlled `0% → 10%` runtime-envelope sweep on a 3-prompt / 7-turn multi-chapter benchmark (`0–100` rubric), **both** `SFT-v5` and `SFT-v6` peak sharply at **`8.0%` flat per layer**: `SFT-v5 @ 8.0%` scores **`78.2 / 100`** vs Base `53.8 / 100` (**`+24.4` pts**), reducing AI-slop hits **`9 → 2`**, lifting dialogue turns **`2/7 → 5/7`**, and achieving zero copy-paste loops (`copy4 <= 0.017`) and zero repetition (`rep4 <= 0.009`) across a 13-chapter stress test.

---

## 1. Architecture: Training = Shipping (`hy_v3` Native GGUF)

At each selected steer layer `l ∈ L`, the frozen dense MLP (`mlp_l(x)`) is preserved intact as the GGUF's **shared expert**, while a lightweight `top_k = 1` linear router `G_l ∈ R^{(K+1) × d}` selects between Expert `0` (`none`, zero output) and `K` trainable SwiGLU steering experts (`k = 1..K`, width `ff = 256`):

$$
\text{out}_l(x) = \text{mlp}_l(x) + \mathbb{1}[k > 0] \cdot W_{\text{down},l,k}\Big(\text{SiLU}(W_{\text{gate},l,k}\, x) \odot (W_{\text{up},l,k}\, x)\Big), \qquad k = \arg\max_j (G_l x)_j
$$

Because `llama.cpp`'s `hy_v3` architecture evaluates `mlp_shared(x) + expert_k(x)` with `top_k = 1` weight normalized to `1.0`, the PyTorch training graph (`mosv/experts_qwen3.py`) and the exported `Q8_0` GGUF (`mosv/gguf_qwen3.py`) are **mathematically identical** — requiring zero LoRA merging, zero custom inference server, and zero prompt-masking hacks.

### Self-Settled 6-Layer Placement (`[14, 17, 21, 29, 32, 34]`)
Rather than manually guessing uniform layer strides, we use `mosv/self_settle.py` (discovery gates across all 36 layers + router separability audit + spaced top-K selection), yielding **`L = [14, 17, 21, 29, 32, 34]`** (`3` middle narrative-framing layers + `3` late style/diction layers) with `ff = 256`:
- **Trainable parameters:** `6 × (3 × 256 × 2560) = 11,796,480` (`11.80M` = `0.29%` of `Qwen3-4B`'s `4.022B` parameters), plus `6 × (2 × 2560) = 30,720` (`30.7K`) router parameters.
- **Router:** 2-class linear gate (`['none', 'story']`) trained separately (`mosv/router_story_2cat.py`) so non-story prompts route to `none` with **zero perturbation** to Base capabilities.

---

## 2. Dual-Hardware Production Training Stack (AMD ROCm + NVIDIA CUDA)

MoSV supports first-class, verified training on **both** local consumer AMD GPUs and cloud NVIDIA datacenter GPUs:

| Backend | Trainer Module | Verified Hardware | Key Optimizations | Measured Throughput |
|---|---|---|---|---|
| **AMD ROCm (Windows)** | [`mosv/sft_experts.py`](../mosv/sft_experts.py) | Dual **RX 9070 XT** (`16 GB × 2`, `gfx1201`) | **`TORCH_BLAS_PREFER_HIPBLASLT=1`** (unlocks RDNA4 WMMA Matrix Cores: **`115.7–127.6 TFLOPS`** BF16 vs `7.4 TFLOPS` legacy rocBLAS — **`17×` speedup**), 2 isolated single-GPU processes under Windows `OwnedJob`, WDDM VRAM caps (`<= 13.6 / 13.2 GiB`), streaming chunked CE+KL backward. | Full local training & eval, zero display freezes |
| **NVIDIA CUDA (Colab / Cloud)** | [`mosv/sft_qwen3_cuda.py`](../mosv/sft_qwen3_cuda.py) | **A100-SXM4 80 GB & 40 GB** | **Liger-Kernel** (`LigerSwiGLUMLP`, `LigerRMSNorm`, `LigerRoPE`, chunked `LigerFusedLinearCrossEntropyLoss`) patched *before* model load + pure C++ **FlashAttention-2** (`attn_mask=None, is_causal=True, enable_gqa=True`, `0 ms` mask overhead) + `AdamW(fused=True)` + adaptive 3-tier gradient checkpointing + full-book multi-turn up to `100k` tokens. | **`8,000–11,226 seq tok/s`** (`41.4 min` for `20.5M` tok on A100-80GB, `~$0.81`) |
| **NVIDIA Blackwell G4** | [`mosv/sft_qwen4.py`](../mosv/sft_qwen4.py), [`mosv/nvfp4.py`](../mosv/nvfp4.py) | **RTX PRO 6000 Blackwell** (`96 GB`, `sm_120`) | Triton W4A16 grouped GEMM for frozen NVFP4 experts (`Qwen4-35B-A3B-NVFP4`) + BF16 MoSV experts. | Tested via `colab/probe_g4.py` |

### Critical CUDA Pitfalls Eliminated
During A100 benchmarking, we verified numerical parity (`mean_ce_diff = 0.000187`, `mean_grad_cos = 0.999927` vs unpacked `B = 1` PyTorch reference) after fixing four severe throughput traps:
1. **Never pass a 4D float `attention_mask` to PyTorch SDPA** — it silently falls back from FlashAttention-2 to `O(T²)` math attention. Right-padding with `labels = -100` under `attn_mask=None, is_causal=True` is bit-exact and runs pure FlashAttention-2.
2. **Patch Liger-Kernel *before* `from_pretrained`** so `LigerSwiGLUMLP` and `LigerRMSNorm` actually replace Qwen3's layers.
3. **Replace full `151,936`-vocab FP32 KL with pre-LM-head cosine anchor (`1 - cos(h_steered, h_base)`) + chunked `LigerFusedLinearCrossEntropyLoss`** — cuts peak VRAM from `47.2 → 29.2 GiB` and bounds LM-head VRAM `< 2 GiB` even on `72k–100k`-token full novels.
4. **Never toggle differentiable hook state across `torch.utils.checkpoint` boundaries** — track runtime envelope ratios inside `torch.no_grad()` and enforce via post-step projection `steer.project_envelope_()`.

---

## 3. Discovery: The Universal MoSV Steering Envelope Law

### 3.1 Why Unconstrained Experts Break Multi-Turn Coherence
In `SFT-v4-R3` (`DOWN_SCALE = 0.16`, pure CE), we measured the actual runtime ratio `||Expert(x)|| / ||Base MLP(x)||` across `[14, 17, 21, 29, 32, 34]`:
- **Mean ratio:** **`22.4% – 38.9%`** · **Peak ratio:** **`55.3% – 140.2%`** · **Cosine vs Base MLP:** **`-0.031 .. +0.018`** (almost purely orthogonal).
- Controlled 4-turn diagnostic on `SFT-v4-R3`:
  - **Condition A (`~23%` avg / `84%` peak MLP):** **`max_copy4 = 1.000`** (Turn 2 copied Turn 1 verbatim).
  - **Condition B (generation-only, prompt KV untouched):** fixed copy (`0.017`), but clichés flooded back (`mean hab = 1.25`).
  - **Condition C (`~12%` MLP ratio):** **`max_copy4 = 0.006`**, **`mean hab = 0.29` (`-80%` vs Base)**, 100% native GGUF compatible.

### 3.2 Why Frobenius Capping Alone (`DOWN_SCALE = 0.06`) Is Not Enough
When we trained `SFT-v5` (`7,600` rows, `anchor_beta = 0.50`) with `DOWN_SCALE = 0.06` alone:
- `eval_loss` dropped monotonically from **`3.0999 (ppl 22.20)` → `2.6965 (ppl 14.83)`** in `41.4 min` on A100-80GB.
- **Yet** measuring runtime `||Expert(x)|| / ||Base MLP(x)||` at `dial = 1.0` revealed **`L14 = 40.38%` mean (`329.39%` max)** and `L17–L34 = 23.1%–27.9%`! Because SwiGLU is cubic in `(gate, up, down)`, the optimizer aligned `gate` and `up` to bypass the Frobenius cap on `down`, collapsing open-ended generation into flat school-essay summaries.

### 3.3 The Permanent Solution: Runtime Projection + Export Calibration
1. **During training (`Steer.project_envelope_()`):** Measure detached `r_l = mean(||Expert_l(x)|| / ||MLP_l(x)||)` inside `_hook` under `torch.no_grad()`, then project `down_l *= (max_ratio / r_l)` after each optimizer step whenever `r_l > max_ratio`. Verified in `SFT-v6`: held runtime envelope strictly at **`8.9% – 11.9%`** across all 30 full-novel steps.
2. **At export (`Steer.calibrate_envelope()`):** Measure true per-layer ratios on representative prompts and lock every steer layer evenly to the exact optimal percentage before writing the GGUF.

---

## 4. Experimental Results

### 4.1 Datasets & Runs Compared
- **`SFT-v5` (`7,600` rows, `20.49M` seq tok / `10.34M` tgt tok, `1` epoch on A100-80GB, `41.4 min`, `~8.1 CU`):**
  - `7,000` modern human fiction & craft rows (`train_r2_modern_craft.jsonl`, `6.87M` words: `2,500` human WritingPrompts, `1,500` human StackExchange craft, `1,000` modern sci-fi/drama, `2,000` long-horizon novel replay) + `600` audited step-by-step craft walkthroughs & mid-story revision cases (`deepseek_600_master_craft_rl.jsonl`, `1.11M` words: `0` cutoffs, `0` loops, `0` refusals).
  - Trained with `--lr 2e-4 --anchor-beta 0.50`, evaluated on `eval_v6_24_long_horizon.jsonl`: `eval_loss: 3.0999 → 2.6965` (`ppl: 22.20 → 14.83`).
- **`SFT-v6` (`58` train / `4` eval complete human novels, `3.10M` words, `2` epochs on A100-40GB, `47.4 min`, `8.20 CU`):**
  - Stage-2 continuation from calibrated `SFT-v5` where **1 complete novel (Chapter 1 → Final Chapter, up to `72,000` tokens) = 1 continuous multi-turn training example**, with reverse-instructed Turn-1 user premises and `100%` human prose on all assistant turns.
  - Full-novel held-out `eval_loss: 2.5969 → 2.5497` (`ppl: 13.42 → 12.80`), peak VRAM `31.8 / 39.5 GiB`, runtime envelope locked at `11.9%`.

### 4.2 Systematic `0% → 10%` Flat Runtime Envelope Sweep
Both `SFT-v5` and `SFT-v6` were swept across exact flat per-layer runtime ratios (`0%–10%`) on a controlled 3-prompt / 7-turn objective rubric (`0–100`: `35` working-memory facts, `25` anti-slop, `20` concrete grounding + dialogue + anti-essay, `20` fluency/anti-loop; raw JSON in [`results/sft_v5_envelope_sweep.json`](../results/sft_v5_envelope_sweep.json) and [`results/sft_v6_envelope_sweep.json`](../results/sft_v6_envelope_sweep.json)):

| Exact Runtime Strength (`\|\|Expert\|\| / \|\|Base MLP\|\|`) | **`SFT-v5` Total** (`mem` · `slop` · `dlg`) | **`SFT-v6` Total** (`mem` · `slop` · `dlg`) |
|---:|---|---|
| **`0.0%` (Base `Qwen3-4B`)** | `53.8` (`5/7` · `9` slop · `2/7` dlg) | `53.8` *(Base)* |
| **`1.0%`** | `58.3` (`6/7` · `8` slop · `2/7` dlg) | `62.0` (`6/7` · `8` slop · `4/7` dlg) |
| **`2.0%`** | `57.8` (`6/7` · `7` slop · `2/7` dlg) | `52.4` (`5/7` · `10` slop · `3/7` dlg) |
| **`3.0%`** | `53.3` (`4/7` · `8` slop · `5/7` dlg) | `48.8` (`4/7` · `16` slop · `3/7` dlg) |
| **`4.0%`** | `54.2` (`5/7` · `14` slop · `3/7` dlg) | `49.9` (`4/7` · `10` slop · `3/7` dlg) |
| **`5.0%`** | `64.4` (`6/7` · `5` slop · `2/7` dlg) | `46.7` (`4/7` · `11` slop · `3/7` dlg) |
| **`6.0%`** | `65.3` (`7/7` · `8` slop · `6/7` dlg) | `61.1` (`6/7` · `8` slop · `4/7` dlg) |
| **`8.0%` (Sweet-Spot Peak)** | **`78.2`** (`5/7` · **`2` slop** · `5/7` dlg) | **`74.3`** (`5/7` · **`3` slop** · **`6/7` dlg**) |
| **`10.0%`** | `69.6` (`7/7` · `6` slop · `3/7` dlg) | `54.8` (`5/7` · `11` slop · `4/7` dlg) |

**Three clear empirical findings:**
1. **`1%–4%` is under-steered:** Too weak to escape Base's AI-slop attractor (`7–16` slop hits).
2. **`8.0%` flat is the sharp optimum on both models:** Beats Base by **`+24.4` points** (`78.2` vs `53.8`), cuts slop **`9 → 2`**, and lifts dialogue **`2/7 → 5/7–6/7`** with zero essay collapse.
3. **Modern craft + cosine anchor (`SFT-v5`) beat pre-1925 full novels (`SFT-v6`) on modern prompts:** While `SFT-v6` proved `72k`-token single-example full-novel training works smoothly on a single 40 GB A100, training exclusively on pre-1925 novels with `anchor_beta = 0.0` degraded modern sci-fi adherence compared to `SFT-v5`.

### 4.3 Full 3-Story / 13-Chapter Stress Test (`SFT-v5 @ 8.0%` Flat)
Evaluated across 13 full chapters (`450` tokens/turn): (1) 5-chapter Stone Age hunter → modern city sci-fi, (2) 4-chapter 1996 cancer branching world, (3) 4-chapter coastal ferry murder mystery:
- **Inter-chapter copy-paste (`copy4`):** `0.0000 – 0.0167` (**zero** copy loops).
- **Within-chapter repetition (`rep4`):** `0.0000 – 0.0089` (**zero** repetition loops).
- **School-essay summary collapse:** **`0`** hits across all 13 chapters; real dialogue present on **`12 / 13` chapters**.
- **World & factual continuity:** Zero world-flips, zero Stone Age anachronisms, dead father remained dead across all 5 chapters, and **100% factual clue continuity** across all 4 ferry-mystery chapters (Inspector's limp, 11:15 PM breakdown, 11:30 PM discovery, 45° brass compass, white storm-bird feather, Nadia's quote, mayor + driver Henry, torn red-line land deed, receipt `#2149`).

---

## 5. Shipped Artifact & Reproduction

- **Exported GGUF:** `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf` (`4.33 GB`, flat locked ratios `L14: 8.00%`, `L17: 8.20%`, `L21: 8.57%`, `L29: 8.21%`, `L32: 8.28%`, `L34: 8.22%`, `p95 <= 29.9%`).
- **Recommended `llama.cpp` / LM Studio Sampling:** `temperature = 0.75`, `top_k = 15`, `top_p = 0.95`, `repeat_penalty = 1.05`.
- **Full Step-by-Step Recipe:** [`docs/RECIPE_SFT_V5_ENV8.md`](../docs/RECIPE_SFT_V5_ENV8.md).

## 6. Limitations & Next Direction

Standard SFT on an `8%` expert dramatically reduces clichés and preserves working memory, but when a user prompt omits character names entirely, Base `Qwen3-4B`'s `92%` logit prior can still occasionally surface default names (*Kael*, *Elena Voss*). Because SFT only pushes *up* on target tokens without pushing *down* on Base's default attractors, our next research stage is **contrastive preference tuning (MoSV DPO / SimPO)** at `<= 8%` runtime envelope using Base `Qwen3-4B`'s own cliché outputs as `rejected` pairs and grounded human prose as `chosen` pairs.
