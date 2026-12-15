# MoSV: Mixture of Steering Vectors

**Token-routed SwiGLU steering experts (`11.80M` / `0.29%` trainable params) for frozen LLMs — compiled natively into a single standard `llama.cpp` `hy_v3` GGUF with zero LoRA merging and zero runtime hacks.**

**[Latest Paper (`paper/mosv.md`)](paper/mosv.md)** · **[Qwen3-4B `SFT-v5-Env8` Recipe](docs/RECIPE_SFT_V5_ENV8.md)** · **[Qwen4-35B-A3B MoE Recipe](docs/RECIPE_QWEN4_35B_ENV8.md)** · **[Steering Envelope Law](docs/STEERING_ENVELOPE_LAW.md)** · **[NVIDIA CUDA / Colab Stack](colab/README.md)** · **[Archive](archive/ARCHIVE_MANIFEST.md)** · **[Hugging Face Collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb)**

> [!NOTE]
> **Now Built & Verified on BOTH AMD ROCm and NVIDIA CUDA:**
> - **AMD ROCm (Windows Native):** Dual **RX 9070 XT (`16 GB × 2`, `gfx1201`)** via [`mosv/sft_experts.py`](mosv/sft_experts.py) (`TORCH_BLAS_PREFER_HIPBLASLT=1` unlocks **`115.7–127.6 TFLOPS`** RDNA4 WMMA BF16 — a `17×` speedup over legacy rocBLAS).
> - **NVIDIA CUDA (Linux / Google Colab):** **A100-SXM4 (40 GB & 80 GB)** via [`mosv/sft_qwen3_cuda.py`](mosv/sft_qwen3_cuda.py) (**Liger-Kernel + pure C++ FlashAttention-2 + chunked fused CE**, `8,000–11,226 seq tok/s`, full `72k–100k`-token single-example multi-turn novels, `41.4 min` / `~$0.81` for `20.5M` tokens) and **Blackwell G4 (`RTX PRO 6000 96 GB`, `sm_120`)** via [`mosv/sft_qwen4.py`](mosv/sft_qwen4.py) & [`mosv/nvfp4.py`](mosv/nvfp4.py).
> - **Inference:** Standard `llama.cpp` / **LM Studio** (`hy_v3` GGUF for Qwen3, `gemma4` GGUF for Gemma 4) — tested on Vulkan, CUDA, and ROCm.

---

## Latest Verified Milestone: `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf` (2026-12-14)

- **Base Model:** `Qwen/Qwen3-4B-Instruct-2507` (`4.0B` frozen) → `4.33 GB` `Q8_0` `hy_v3` GGUF
- **Expert Layout:** Self-settled **`6 × 256`** SwiGLU story expert on layers **`[14, 17, 21, 29, 32, 34]`** (`11.80M` trainable expert params = `0.29%` of `4.022B` Base + `30.7K` router params) + 2-class token router (`['none', 'story']`, `top_k = 1`)
- **Universal Steering Envelope Law (Key Discovery):**
  - Weight Frobenius caps alone (`DOWN_SCALE = 0.06`) do not prevent SwiGLU `gate * up * down` alignment from creeping to `25–40%` runtime perturbation (`||Expert(x)|| / ||Base MLP(x)||`), which smears multi-turn KV caches and collapses prose into dry summaries.
  - Enforcing a **hard runtime envelope projection** (`Steer.project_envelope_()`) during training and locking all 6 layers evenly to **`8.0%` flat** at export (`Steer.calibrate_envelope()`) hits the exact empirical optimum.

### Systematic `0% → 10%` Runtime Envelope Sweep (`3` Prompts / `7` Turns, `0–100` Objective Rubric)

| Exact `\|\|Expert\|\| / \|\|Base MLP\|\|` | **`SFT-v5`** (`mem` · `slop` · `dlg`) | **`SFT-v6` Full-Novel** (`mem` · `slop` · `dlg`) |
|---:|---|---|
| **`0.0%` (Base `Qwen3-4B`)** | `53.8` (`5/7` · `9` slop · `2/7` dlg) | `53.8` *(Base)* |
| **`1.0%`** | `58.3` (`6/7` · `8` slop · `2/7` dlg) | `62.0` (`6/7` · `8` slop · `4/7` dlg) |
| **`4.0%`** | `54.2` (`5/7` · `14` slop · `3/7` dlg) | `49.9` (`4/7` · `10` slop · `3/7` dlg) |
| **`6.0%`** | `65.3` (`7/7` · `8` slop · `6/7` dlg) | `61.1` (`6/7` · `8` slop · `4/7` dlg) |
| **`8.0%` (Peak Sweet Spot)** | **`78.2`** (`5/7` · **`2` slop** · `5/7` dlg) | **`74.3`** (`5/7` · **`3` slop** · **`6/7` dlg**) |
| **`10.0%`** | `69.6` (`7/7` · `6` slop · `3/7` dlg) | `54.8` (`5/7` · `11` slop · `4/7` dlg) |

- **3-Story / 13-Chapter Full Stress Test (`SFT-v5 @ 8.0%` Flat):** `copy4 <= 0.017` (zero copy-paste), `rep4 <= 0.009` (zero loops), `0` school-essay collapse hits, dialogue on `12/13` chapters, zero world-flips/anachronisms, and 100% factual clue continuity across a 4-chapter murder mystery.

---

## Latest MoE Exploration: `Qwen4-35B-A3B` (`v2 allclean`, 2026-12-15)

- **Setup:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`--ple-device cpu`), `K=6` self-settled GDN layers **`[14, 18, 22, 26, 32, 37]`** (`ff=256`, `9.44M` trainable params = `0.31%` of 3B active), trained `250` steps (`16.38M` tokens) on `26.05M` words of filtered anti-slop human fiction (`results/qwen4_35b_v2_env8_sweep.json`, [`docs/RECIPE_QWEN4_35B_ENV8.md`](docs/RECIPE_QWEN4_35B_ENV8.md)).
- **What worked cleanly:**
  - **F-19 gauge stability:** `sqrt(scale)` envelope projection + `Steer.rebalance_()` held exact `||up|| / ||down|| = 1.000`, `0 / 1,536` dead neurons, `grad_norm` median `0.3957` (`max 1.7667`), and exact `7.86%–8.10%` flat runtime envelope.
  - **Metrics & speed:** Held-out `eval16` dropped `2.4130 (ppl 11.17) → 2.2633 (ppl 9.61, -1.56 PPL)`; 2-class cosine router hit `99.1%–100%` story / `95.1%–97.9%` none / `98.1%–100%` hard-neg; `Q8_0` `shexp 512→768` GGUF matched Base speed at **`56–57 tok/s`** on Vulkan (`300k` ctx, `Q4_0` KV, `-np 1`).
  - **Thinking OFF:** MoSV v2 beat Base on 3-chapter spatial and language-barrier continuity (zero plot holes vs Base's Ch. 2 tunnel flip & language amnesia).

### Current Limitations & Research Notes (PRs & Fixes Welcome!)

1. **Thinking-ON vs. pure SFT ceiling on strong MoE base models:** With **Thinking ON** (`enable_thinking=True`), Base `Qwen4-35B-A3B` already resolves multi-chapter plot and voice inside `<think>` at high editorial quality. Pure NLL SFT on a corpus heavy in 1900s–1960s public-domain novels (`75%` FadedPage) pulls Base's crisp modern voice toward heavier run-on syntax, and `shexp` fires prose-only vectors inside `<think>...</think>`. **Next direction (`v3`):** DPO/KTO preference tuning on Base's own outputs (modern craft `chosen` vs. Base's own weak/cliché `rejected`) + `<think>`-masked routing/training.
2. **`llama.cpp` `qwen4exp` `expert_count` constraint (`F-20`):** `llama.cpp` 2.86.1 requires `expert_count = 256` untouched (257/258 corrupts output even with all-zero extra experts). As a result, Qwen4 GGUF export currently uses always-on shared-expert expansion (`shexp 512→768`, `~3–5%` effective influence via Qwen4's native shared-expert sigmoid) rather than the selective PyTorch 2-class router (`99%+` ON/OFF).
3. **Contributions welcome:** Issues, PRs, and fixes are very welcome — especially `<think>`-aware gating, DPO/KTO MoSV trainers, and native `llama.cpp` dynamic extra-expert routing for `qwen4exp`!

---

## Repository Map

| Directory / File | Purpose |
|---|---|
| [`paper/mosv.md`](paper/mosv.md) | **Latest authoritative paper** (AMD + NVIDIA stack, Envelope Law, `0–10%` sweep, `SFT-v5-Env8`). Earlier drafts in [`paper/archive/`](paper/archive/) are marked **REDACTED BY AUTHOR**. |
| [`docs/RECIPE_SFT_V5_ENV8.md`](docs/RECIPE_SFT_V5_ENV8.md) | Qwen3-4B end-to-end training, calibration (`8.0%` flat), GGUF export, and LM Studio settings recipe. |
| [`docs/RECIPE_QWEN4_35B_ENV8.md`](docs/RECIPE_QWEN4_35B_ENV8.md) | Qwen4-35B-A3B MoE (`NVFP4` A100 training, F-19 `sqrt(scale)` rebalance, `Q8_0` `shexp 512→768` GGUF export, v1/v2 results & Thinking-ON findings). |
| [`docs/STEERING_ENVELOPE_LAW.md`](docs/STEERING_ENVELOPE_LAW.md) | Full norm diagnostics, `project_envelope_()` math, and `0% → 10%` sweep breakdown. |
| [`mosv/experts_qwen3.py`](mosv/experts_qwen3.py) | `Steer` module (`hy_v3`-exact PyTorch SwiGLU experts, `project_envelope_()`, `rebalance_()`, `measure_envelope()`, `calibrate_envelope()`, `to_moe()`). |
| [`mosv/gguf_qwen3.py`](mosv/gguf_qwen3.py) | Native `hy_v3` GGUF builder (`build`), fast `0.04s` in-place patcher (`patch_inplace`), and `scale_moe_layers()`. |
| [`mosv/gguf_qwen4_shexp.py`](mosv/gguf_qwen4_shexp.py) | Qwen4-35B-A3B `Q8_0` shared-expert (`512→768`) GGUF exporter (`expert_count=256` untouched, Shard 2 hard-linked). |
| [`mosv/sft_qwen3_cuda.py`](mosv/sft_qwen3_cuda.py) | **NVIDIA CUDA / A100** Liger-Kernel + FlashAttention-2 trainer (single-turn & `100k`-token full-book multi-turn). |
| [`mosv/sft_experts.py`](mosv/sft_experts.py) | **AMD ROCm Windows** 2-replica zero-offload trainer (`TORCH_BLAS_PREFER_HIPBLASLT=1`, WDDM VRAM safety, streaming CE+KL). |
| [`mosv/self_settle.py`](mosv/self_settle.py) | Automated layer placement (discovery gates + router audit + spaced top-K). |
| [`mosv/sft_qwen4.py`](mosv/sft_qwen4.py), [`mosv/nvfp4.py`](mosv/nvfp4.py), [`colab/`](colab/README.md) | **NVIDIA A100 / Blackwell G4** NVFP4 Triton grouped-GEMM trainer for `Qwen4-35B-A3B-NVFP4` (3-tier adaptive checkpointing, `--loss cce`, `--ple-device cpu`). |
| [`mosv/router_story_2cat.py`](mosv/router_story_2cat.py) | 2-class (`none` vs `story`) sequential in-RAM token router trainer. |
| [`tests/`](tests/) | Active stack unit & parity test suite (`pytest -q` — `15 passed, 1 skipped`). |
| [`archive/`](archive/ARCHIVE_MANIFEST.md) | Archived earlier code, docs, results, model cards, and tests (preserved with git history). |

---

## Quick Training Commands

### Option A — NVIDIA CUDA / Google Colab A100 (`~41 min`, `~$0.81`)
```bash
pip install liger-kernel
python3 mosv/sft_qwen3_cuda.py \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --data data_review/qwen4b/sft_v4_r2_modern_craft/train_r2_modern_craft.jsonl \
         data_review/qwen4b/story_playbooks/deepseek_600_master_craft_rl.jsonl \
  --eval-data data_review/qwen4b/v6_novels/eval_v6_24_long_horizon.jsonl \
  --out-dir checkpoints/sft_v5 \
  --layers 14,17,21,29,32,34 --ff 256 --epochs 1 --batch-size 16 \
  --lr 2e-4 --anchor-beta 0.50 --down-scale 0.06 --max-mlp-ratio 0.08
```

### Option B — AMD ROCm Windows Dual RX 9070 XT
```powershell
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
python -m mosv.sft_experts \
  --data data_review/qwen4b/sft_v4_r2_modern_craft/train_r2_modern_craft.jsonl \
         data_review/qwen4b/story_playbooks/deepseek_600_master_craft_rl.jsonl \
  --eval-data data_review/qwen4b/v6_novels/eval_v6_24_long_horizon.jsonl \
  --out-dir checkpoints/sft_v5_rocm \
  --layers 14,17,21,29,32,34 --ff 256 --epochs 1 --batch-size 16 \
  --lr 2e-4 --kl-beta 0.05 --down-scale 0.06 --max-mlp-ratio 0.08
```

### Calibrate to Exact `8.0%` Flat & Export GGUF
```python
report = steer.calibrate_envelope(model, cal_ids, target_ratio=0.08, max_p95_ratio=0.30, inplace=True)
gguf_qwen3.build(base_gguf, out_gguf, steer.to_moe())
```

### Recommended Inference Settings (`llama.cpp` / LM Studio)
- `temperature = 0.75` · `top_k = 15` · `top_p = 0.95` · `repeat_penalty = 1.05`

---

## Verification & Tests

```bash
pytest -q
```

## License

Apache 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
