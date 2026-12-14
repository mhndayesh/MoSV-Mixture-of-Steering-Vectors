# MoSV v4 Creative Writing Pipeline (Qwen3-4B) — Complete Architecture & Guide

**Updated:** `2026-12-08`  
**Status:** Verified (`94` unit tests passing, 0 OOMs, 0.00 GiB Windows WDDM shared-RAM spill across both RX 9070 XT 16 GB GPUs).

---

## 1. What Works vs. What Failed (Empirical Summary)

| Approach | Outcome | Why |
| :--- | :---: | :--- |
| **4-Expert Soft Top-2 On-Policy MoSV GRPO** (`v4_mosv_grpo_4cat_top2`, `mosv/grpo.py`) | **BEST — STATISTICALLY SIGNIFICANT** (`39.05` vs `36.52` = **`+2.54`**, 95% CI **`[+0.69, +4.33]`**, **`23W / 9L` (`71.9%`)**, `96/96` clean stops across `576` evals) | Combines 4 orthogonal token-span specialists (`none`, `dialogue`, `first_person`, `third_person_narrative`) with **Soft Top-2 (`SOFTMAX`, `expert_used_count=2`) confidence blending** + **Phase A Router Jitter (`0.08`)** + Qwen3's always-on Shared Expert, nearly doubling the 2-class Top-1 gain (`+1.37 -> +2.54`) with tighter prose (`1474` vs `1579` tokens). |
| **2-Class Top-1 On-Policy MoSV GRPO** (`v4_mosv_grpo_routed`, `mosv/grpo.py`) | **WORKS** (`37.89` vs `36.52` = `+1.37`, CI `[-0.39, +3.16]`, `21W / 11L` across `576` evals, `Seed 0: +3.98`) | Keeps 100% of Qwen3's modern genre voices, wit, and non-creative skills (`99%+` `none` accuracy) frozen while training 1 creative SwiGLU expert at layers `9, 18, 27`. |
| **Token-Span + Hypersphere 4-Class MoE Router** (`mosv/router_creative.py`) | **WORKS** (`80–99%` unseen token accuracy across all 4 classes) | Supervises exact spoken tokens inside quotation marks as `dialogue`, unambiguous outside-quote pronoun density as `first_person` vs `third_person_narrative`, and normalizes each token $x_t / \|x_t\|_2$ (`argmax(G @ x)` invariant in `llama.cpp` `hy_v3`). |
| **Story-Level 5-Way Overlapping Genre Router** (`archived: router_v4_5cat.pt`) | **FAILED** (`39–57%` unseen creative accuracy) | POV, quote density, and sci-fi/realistic genre overlap inside stories, and labeling whole dialogue stories with one scalar forced contradictory labels onto non-spoken narrative lines. |
| **Reusing Coding Router (`router.pt`) for Creative Writing** (`archived: router_nov30_coder_only.pt`) | **BROKEN BUG** (`99.4–99.9%` story tokens sent to `none`) | `router.pt` was fitted on `['none', 'debugging', 'system_design']`. `load_or_project_router` in `mosv/grpo.py` now blocks projecting non-creative routers onto creative classes. |
| **Off-Policy Full-Weight SFT on Public-Domain Gutenberg** (`archived: v4_full_sft`, `v4_wiseft_*`) | **FAILED** (`-4.34` at `alpha=0.20`, `-6.12` at `alpha=0.30`; `30/32` loops at `alpha=1.00`) | Lowers book `val_loss` (`3.1612 -> 2.5754`) cleanly, but 19th-century Gutenberg + 2023 Dolly/OASST2 prose flattens modern satire (Terry Pratchett), sci-fi, and contemporary dialogue. |

---

## 2. Exact Windows 2-GPU Hardware & WDDM Zero-Spill Map

Never violate the display-card VRAM ceiling — exceeding **`10.60 GiB` Dedicated VRAM** on the display GPU causes Windows WDDM to evict pages into PCIe Shared System RAM (`2.5x–4x` slowdown).

| Physical GPU (2× AMD Radeon RX 9070 XT 16 GB) | Windows LUID | PyTorch Index | `llama.cpp` Vulkan Index | Idle Dedicated | Safe Dedicated Ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Headless Compute Card** (PCI Bus 6) | `luid_0x1807c` | **`HIP 0` (`cuda:0`)** | **`Vulkan1`** | `0.02 GiB` | `~12.6 GiB` (`--memory-share 0.80`) |
| **Windows Display Card** (PCI Bus 3) | `luid_0x15891` | **`HIP 1` (`cuda:1`)** | **`Vulkan0`** | `2.87–4.20 GiB` | **`< 10.40 GiB` total** (`~5.2 GiB` workload) |

### Verified Zero-Spill Phase Allocation & Speed Optimizations
1. **34-Slot Parallel-Boot 2-GPU Rollouts (`mosv/grpo.py`):** `6` slots on `Vulkan0` (`~9.81 GiB` total Dedicated even under `4.5 GiB` desktop load) + `28` slots on `Vulkan1` (`~8.54 GiB` Dedicated), booted concurrently across both cards with `0.15s` health polling and `0.04s` in-place GGUF MoE tensor patching (`mosv/gguf_qwen3.py`, `patch_inplace`).
2. **6-Slot 2-GPU Local 35B Judge (`Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`):** `-dev Vulkan0,Vulkan1 -ts 24,76 -np 6 -c 36864 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --no-mmap` (`9.19 GiB` on `Vulkan0`, `12.69 GiB` on `Vulkan1`, `0.00 GiB` spill — `85–98s` per 16-group wave + concise `max 6 words` notes).
3. **Isolated ROCm Subprocess GRPO Update (`mosv/grpo.py` & `mosv/experts_qwen3.py`):** Sync-free static-shape batched SwiGLU expert hook (`dial=0.0` fast bypass), fused `-F.cross_entropy` target logprobs at `HEAD_SLICE=1024`, unmasked right-padded causal FlashAttention SDPA, GPU-side scalar metric accumulation (zero mid-epoch CPU-GPU syncs), and isolated `--_gpu-worker` subprocess (`10.69 GiB` peak VRAM, returning headless VRAM to **`0.02 GiB`** every wave).
4. **Live WDDM Monitoring:** `mosv.reward_writing.sample_wddm_vram()` logs Windows `typeperf` Dedicated & Shared GiB directly into `log.jsonl` and `summary_robust.json`.

---

## 3. Clean Dataset Suite (`../creative data/v4_suite`)

100% free of Reddit/LitBench, Claude/Gemini/OpenAI synthetic outputs, and non-commercial (`CC-BY-NC`) data; 13-gram decontaminated against EQ-Bench Creative Writing v3:

- `1_cpt/cpt_human_prose_and_craft.jsonl` (`12,255` rows, `~19.33M` tokens): Public-domain literature, craft books, and cleaned Writing StackExchange (`CC-BY-SA-4.0`).
- `2_sft/sft_creative_human_eq70.jsonl` (`3,354` rows, `~7.54M` tokens): Quality-gated (`EQ >= 70.0`, mean `82.58`) human scenes across `646` books with DeepSeek back-translated prompts.
- `2_sft/sft_general_mix.jsonl` (`9,999` rows, `~2.29M` tokens): Permissive human general data (`databricks-dolly-15k`, `OpenAssistant/oasst2`, `openai/gsm8k`).
- `3_dpo/dpo_human_vs_open_llm.jsonl` (`320` rows): Human chapters vs open-weights (`mistral-nemo`, `yi-34b`, `bagel-7b`) rejections.
- `4_rl/rl_prompts.jsonl` & `4_rl/rl_prompts_4cat.jsonl` (`7,381` prompts): Diverse creative writing prompts tagged across `dialogue`, `first_person`, and `third_person_narrative` for stratified RL wave sampling.
- `5_holdout/sft_creative_val.jsonl` (`250` book-disjoint stories) & `5_holdout/rl_prompts_val.jsonl` (`200` prompts).

---

## 4. Core Code Modules Kept & Tested (`mosv/`)

- **`mosv/router.py` & `mosv/router_creative.py`:**
  - `dialogue_spans=True`: labels exact answer tokens inside `"..."` / `“...”` quotation marks as `dialogue` and outside-quote tokens by narrative POV (`first_person` vs `third_person_narrative`).
  - `answer_only=True`: masks prompt tokens when a prompt does not specify POV, avoiding prompt-region label noise, and skips the fixed 3-token `<|im_start|>user\n` chat header.
  - `unit_norm=True`: per-token unit-hypersphere normalization $x_t / \|x_t\|_2 \times 16$ with cosine-annealed `AdamW`, preventing high-norm attention-sink tokens from skewing the zero-bias `hy_v3` linear gate while preserving exact `argmax(G @ x)` GGUF compatibility.
  - **Exact Domain Symmetry (`600` human + `512` modern Qwen3-4B stories in BOTH `first_person` and `third_person_narrative`):** Eliminates era/formatting shortcuts (`**Title**`, em-dashes, sci-fi diction).
  - **Measured Unseen Held-Out Answer Accuracy (`router_v4_4cat.pt`, `439,053` train tokens across `730` unseen held-out texts):**
    - `none`: **`97.9%` (L9) / `98.4%` (L18) / `97.3%` (L27)**
    - `dialogue`: **`83.1%` (L9) / `83.4%` (L18) / `82.6%` (L27)**
    - `third_person_narrative`: **`80.3%` (L9) / `84.8%` (L18) / `88.8%` (L27)**
    - `first_person`: **`75.9%` (L9) / `80.2%` (L18) / `81.0%` (L27)**
  - **Live 32 EQ-Bench v3 Stories Accuracy (Chat-Templated, Identical to `llama.cpp`):**
    - Creative-vs-`none` Gate: **`99.83%` (L9) / `99.99%` (L18) / `99.80%` (L27)**
    - `dialogue`: **`88.9%` (L9) / `92.4%` (L18) / `89.0%` (L27)**
    - `first_person`: **`82.5%` (L9) / `81.5%` (L18) / `90.2%` (L27)**
    - `third_person_narrative`: **`74.5%` (L9) / `67.1%` (L18) / `76.1%` (L27)**
  - **Live EQ-Bench v3 32-Story Token Traffic Share (L27):** `dialogue: 26.3%`, `first_person: 43.0%`, `third_person_narrative: 30.6%`, `none: 0.2%`.
- **`mosv/grpo.py`:**
  - Minibatch clipped PPO/GRPO (`--grad-accum-chunks 4`), true frozen-base reverse-KL (`steer.dial = 0.0` for `ref_lp`) separated from online rollout behavior `old_lp`, per-sequence length normalization (`1 / (mb_seq_count * len(a_i))`), auto-adoption of multi-expert router classes, stratified prompt sampling across categories (`_sample_stratified`), `--reuse-pool-scored`, and isolated ROCm worker subprocess (`--judge local`).
- **`mosv/reward_writing.py`:**
  - 4-way shuffled comparative critic returning `S`, `I`, `Q`, `penalty`, `good_spans`, and `bad_spans` (`max_tokens >= 2000`, `finish_reason == "stop"`, `judge_fallback` group dropping).
  - Audited `span_token_weights`: strictly `0.0` on ties (`base_adv == 0`), never boosts `good_spans` on losing drafts (`base_adv < 0`), scales smoothly with `|base_adv|`, and penalizes `bad_spans` / AI clichés / chat preambles.
  - Supports DeepSeek API (`sk-...`), OpenRouter (`sk-or-...`), and local 2-GPU `Qwen3.6-35B-A3B` (`local_judge_server`).
- **`mosv/eqbench_eval.py`:**
  - `max_tokens=3000`, all 22 EQ-Bench v3 criteria required with retries, multi-pass (`--passes 3`) and multi-seed (`--seeds 3`) pooling, judge-keyed cached Base scores (`checkpoints/qwen4b/eval_cache/`), and paired per-prompt bootstrap 95% CIs.
- **`mosv/full_sft_2gpu.py`:**
  - Race-free manual 2-GPU layer placement (`_Cross` synchronized host-staged transfers), zero-extra-VRAM `StochasticAdafactor` + `KahanAdafactor`, `512`-token detached-proxy cross-entropy (saves `2.8 GB` logit VRAM), `--freeze-embeddings`, and built-in post-SFT `--wiseft-alpha` interpolation.

---

## 5. End-to-End Commands (PowerShell, Repo Root)

### Step 1: Build & Train the 4-Category Token-Span Creative Router
```powershell
$env:MOSV_MODEL = "qwen4b"
python -m mosv.router_creative `
  --v4-dir "..\creative data\v4_suite" `
  --out checkpoints\qwen4b\router_v4_4cat.pt
```

### Step 2: Run 4-Expert Soft Top-2 On-Policy MoSV GRPO (`--judge local` or `--judge deepseek`)
```powershell
$env:MOSV_MODEL = "qwen4b"
python -m mosv.grpo `
  --run v4_mosv_grpo_4cat_top2 `
  --prompts "..\creative data\v4_suite\4_rl\rl_prompts_4cat.jsonl" `
  --router checkpoints\qwen4b\router_v4_4cat.pt `
  --router-top-k 2 --router-jitter 0.08 `
  --judge local `
  --torch-hip 0 --memory-share 0.80 `
  --cards 2 --pool-prompts 64 --pool-epochs 3 --grad-accum-chunks 4 `
  --steps 12 --prompts-per-step 16 --online-epochs 2 `
  --max-new 1100 --lr 1.5e-4 --kl-beta 0.06 --save-every 1
```

### Step 3: Evaluate on EQ-Bench Creative Writing v3 (`3` Seeds × `3` Passes = `288` Evals/Side)
```powershell
$env:MOSV_MODEL = "qwen4b"
python -m mosv.eqbench_eval `
  --name v4_mosv_grpo_4cat_top2 `
  --gguf checkpoints\qwen4b\v4_mosv_grpo_4cat_top2\final.gguf `
  --out checkpoints\qwen4b\v4_mosv_grpo_4cat_top2\eqbench-v3-4096-3seeds `
  --judge local --passes 3 --seeds 3
```

### Step 4: Run Regression & Unit Test Suite
```powershell
$env:HIP_VISIBLE_DEVICES = "-1"
python -m pytest -q
```

---

## 6. Repository & Archive Layout

- **Active Checkpoints (`checkpoints/qwen4b/`):**
  - `eval_cache/` — Cached `Base` (`Qwen3-4B-Instruct-2507` `Q8_0`) EQ-Bench v3 generations & multi-pass scores (`seed 0..2`, `36.52` pooled mean).
  - `router_v4_4cat.pt` — Polished 1:1 domain-symmetric 4-category token-span creative router (`none`, `dialogue`, `first_person`, `third_person_narrative`).
  - `v4_mosv_grpo_4cat_top2/` — **Best flagship 4-expert Soft Top-2 MoSV GRPO model** (`final.gguf`, also exported to `C:\llm\models\qwen3-4b-steer\qwen4b\MoSV-Qwen3-4B-Creative-v4-4Cat-Top2-Q8_0.gguf`, `sha256: aadd222d27090eaae54eef084886b35fbe9cc31dbec01142824ae47250739e8c`; tracked metrics in `results/creative_v4_4cat_top2_qwen3_4b.json`).
  - `router_v4_creative.pt` — Verified 2-category (`none`, `story`, `99.0–99.98%` accuracy) baseline creative router.
  - `v4_mosv_grpo_routed/` — Verified 2-category Top-1 MoSV GRPO baseline (`final.gguf`, `37.89` vs `36.52` = `+1.37`, `21W / 11L`, `96/96` clean stops).
- **Archived Broken / Superseded Runs (`archive/qwen4b_broken_and_superseded/`):**
  - Pre-audit `v2_*`, `full_cpt_stage1`, `prompt_cpt_stage1`, `dial_sweep_4096` runs; `router_nov30_coder_only.pt` (coding router); `router_v4_5cat.pt` (`39–57%` overlapping 5-way story router); and diagnostic off-policy Gutenberg SFT runs (`v4_full_sft`, `v4_wiseft_*`). Full manifest in `archive/ARCHIVE_MANIFEST.md`.
