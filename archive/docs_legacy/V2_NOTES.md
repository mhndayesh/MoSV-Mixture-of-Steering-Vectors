# MoSV v2/v3 Training Notes & Audit Log (Qwen3-4B)

## 1. Robust Re-Evaluation of Session Runs (`mosv.eqbench_eval`, 3 passes, cached Base = `43.04`)

Re-scoring all generated `4,096`-token outputs with `max_tokens=3000` (0% judge truncation, all 22 criteria enforced, 3 passes averaged against cached Base `43.04`):

| Run | Clean Stops / Loops | Model Mean | Cached Base | Delta | 95% Bootstrap CI | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_vs_itself` (sanity check) | `32 / 0` | `42.89` | `43.04` | `-0.15` | `[-2.22, +1.73]` | No |
| `v2_general_span` (`dial=0.50`) | `32 / 0` | `41.70` | `43.04` | `-1.34` | `[-4.37, +1.44]` | No |
| `v2_general_span` (`dial=0.75`) | `32 / 0` | `40.65` | `43.04` | `-2.39` | `[-5.29, +0.50]` | No |
| `v2_general_span` (`dial=1.00`) | `32 / 0` | `42.22` | `43.04` | `-0.82` | `[-3.85, +2.15]` | No |
| `v2_general_span` (`dial=1.25`) | `32 / 0` | `40.90` | `43.04` | `-2.14` | `[-4.73, +0.30]` | No |
| `v2_general_span` (`dial=1.50`) | `32 / 0` | `40.90` | `43.04` | `-2.14` | `[-4.74, +0.41]` | No |
| `exp1_straight_cpt` (old 2-GPU + LitBench) | `30 / 2` | `37.05` | `43.04` | `-5.99` | `[-9.04, -3.04]` | Yes (worse) |
| `exp1_straight_cpt_plus_rl` | `28 / 4` | `36.19` | `43.04` | `-6.85` | `[-10.01, -3.90]` | Yes (worse) |
| `exp2_prompt_cpt` (packed chat + LitBench) | `17 / 15` | `27.45` | `43.04` | `-15.59` | `[-18.63, -12.63]` | Yes (worse) |
| `exp2_prompt_cpt_plus_rl` | `13 / 19` | `26.65` | `43.04` | `-16.39` | `[-19.52, -13.15]` | Yes (worse) |

## 2. Root Causes Found in Audit (`2026-12-08`)

1. **Judge truncation & uncached base (`eval_eqbench_qwen.py` -> fixed in `mosv/eqbench_eval.py`):**
   - `max_tokens=900` cut off ~17% of judge replies before finishing all 22 scores, and re-judging `base.jsonl` once per run caused Base's mean to wander between `33.10` and `41.99` (SD `2.94`).
2. **GRPO 1-step-per-epoch & `old_lp == ref_lp` (`mosv/grpo.py`):**
   - `opt.step()` previously fired once after all chunks (`5` epochs = `5` total steps), leaving `v2_general_span` almost indistinguishable from Base. Fixed with `--grad-accum-chunks` minibatch stepping, true frozen-base `ref_lp` (`steer.dial=0.0`), separate online behavior `old_lp`, and per-sequence length normalization.
3. **2-GPU `device_map` P2P race & bf16 Adafactor underflow (`mosv/full_sft_2gpu.py`):**
   - `device_map` across two RX 9070 XTs on Windows ROCm intermittently corrupted forward passes (`loss = 11.91`) and shrank GPU-0 gradients by ~28%, while pure-bf16 Adafactor at `lr=1.5e-5` lost ~83% of updates to bf16 rounding. Fixed with synchronized host-staged `_Cross` handoffs and `KahanAdafactor`.
4. **Data hygiene & licensing (`creative data/v4_suite`):**
   - Removed all Reddit/LitBench datasets (`r/` links, `Edit:`, upvote optimized twist stories), WildChat GPT-4 SFT answers (which scored `35.5` on EQ-Bench, below Base's `43.0`), non-commercial `no_robots`, and Claude/Gemini synthetic datasets. Replaced with quality-gated (`EQ >= 70`) public-domain human fiction scenes paired with DeepSeek back-translated prompts plus Apache-2.0/CC-BY-SA/MIT human general replay data (`oasst2`, `dolly-15k`, `gsm8k`).
5. **Silent coding-router mismatch (`checkpoints/qwen4b/router.pt` -> fixed with `router_v4_creative.pt` & domain guard in `mosv/grpo.py`):**
   - `checkpoints/qwen4b/router.pt` was fitted on `['none', 'debugging', 'system_design']` (November 30 coding run). Projecting it onto `['none', 'story']` caused **`99.4%–99.9%` of creative-writing tokens** on EQ-Bench to route to `"none"` (`0.0` expert).
   - Fitted `checkpoints/qwen4b/router_v4_creative.pt` (`['none', 'story']`) on `1,668` clean `v4` creative + non-creative texts (`400` unseen held-out texts): **`99.01%–99.09%` `none` accuracy** and **`99.88%–99.98%` `story` accuracy** (`99.2%` of EQ-Bench story tokens routed to `"story"`, `99.3%` of math tokens routed to `"none"`), and added a hard guard in `load_or_project_router` refusing to project non-creative routers onto creative classes.
6. **Windows WDDM 2-GPU VRAM & ROCm `rocBLAS` Workspace Isolation (`mosv/grpo.py`, `mosv/reward_writing.py`):**
   - Display RX 9070 XT (`luid_0x15891` = `Vulkan0` = `HIP 1`) spills to shared system RAM above **`10.60 GiB` Dedicated VRAM**; Headless RX 9070 XT (`luid_0x1807c` = `Vulkan1` = `HIP 0`) holds up to `~12.5 GiB` cleanly.
   - ROCm retains `~2.5–5.5 GiB` of C++ `rocBLAS`/`MIOpen` workspace inside a Python process after `loss.backward()` even after `model.to("cpu"); torch.cuda.empty_cache()`.
   - Running `--judge local` (`Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` across `Vulkan0,Vulkan1 -ts 35,65 --no-mmap`) now keeps the orchestrator on CPU (`HIP_VISIBLE_DEVICES=-1`), runs 38-slot 2-GPU rollouts (`9.39 GiB` display / `7.93 GiB` headless), runs 4-slot 2-GPU 35B judging (`9.23 GiB` display / `11.09 GiB` headless), and dispatches PyTorch clipped-GRPO updates to an isolated ROCm subprocess (`9.44 GiB` headless, returning to `0.02 GiB` on exit) — **zero OOM and zero shared-RAM spill across all phases**.

## 3. Clean `v4` Results (`Qwen3.6-35B-A3B` 2-GPU Zero-Spill Judge, All 22 Criteria Required, `max_new=4096`)

| Run | Protocol (`Seeds × Passes`) | Clean Stops / Loops | Model Mean | Cached Base | Delta | 95% Bootstrap CI | Wins / Losses / Ties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_full_sft` (`alpha=1.00`, raw 2-GPU SFT) | `1 × —` | `1 / 30` | — | — | — | — | Exited post-RLHF basin |
| `v4_wiseft_a30` (`alpha=0.30` WiSE-FT SFT) | `1 × 3` (`96` evals) | `30 / 2` | `29.86` | `35.98` | `-6.12` | `[-9.16, -3.23]` | `6 / 26 / 0` |
| `v4_wiseft_a20` (`alpha=0.20` WiSE-FT SFT) | `1 × 3` (`96` evals) | `31 / 1` | `31.63` | `35.98` | `-4.34` | `[-6.99, -1.75]` | `12 / 20 / 0` |
| `v4_mosv_grpo_clean` (old `0.3%` router, `dial=1.0`) | `1 × 3` (`96` evals) | `32 / 0` | `36.60` | `35.98` | `+0.62` | `[-2.69, +3.99]` | `16 / 16 / 0` |
| `v4_mosv_grpo_clean` (old `0.3%` router, `dial=1.5`) | `2 × 3` (`192` evals) | `64 / 0` | `37.68` | `36.48` | `+1.20` | `[-0.90, +3.32]` | `19 / 13 / 0` |
| `v4_mosv_grpo_routed` (`99.2%` router, `dial=0.75`) | `2 × 3` (`192` evals) | `64 / 0` | `36.51` | `36.48` | `+0.03` | `[-2.19, +2.26]` | `17 / 15 / 0` |
| **`v4_mosv_grpo_routed` (`99.2%` router, `dial=1.00`, Seed 0)** | **`1 × 3` (`96` evals)** | **`32 / 0`** | **`39.96`** | **`35.98`** | **`+3.98`** | **`[+0.65, +7.45]`** | **Significant (`lo > 0`)** |
| **`v4_mosv_grpo_routed` (`99.2%` router, `dial=1.00`, 2 Seeds)** | **`2 × 3` (`192` evals)** | **`64 / 0`** | **`38.53`** | **`36.48`** | **`+2.05`** | **`[-0.13, +4.36]`** | **`20 / 11 / 1`** |
| **`v4_mosv_grpo_routed` (`99.2%` 2-class Top-1, `dial=1.00`, 3 Seeds)** | **`3 × 3` (`288` evals)** | **`96 / 0`** | **`37.89`** | **`36.52`** | **`+1.37`** | **`[-0.39, +3.16]`** | **`21 / 11 / 0` (`65.6%` wins)** |
| `v4_mosv_grpo_routed` (`99.2%` 2-class Top-1, `dial=1.25`) | `2 × 3` (`192` evals) | `64 / 0` | `37.44` | `36.48` | `+0.96` | `[-1.48, +3.17]` | `18 / 14 / 0` |
| **`v4_mosv_grpo_4cat_top2` (`router_v4_4cat.pt`, Soft Top-2 + Jitter, Seed 0)** | **`1 × 3` (`96` evals)** | **`32 / 0`** | **`41.36`** | **`35.98`** | **`+5.38`** | **`[+2.16, +8.67]`** | **`20 / 12 / 0` (Significant)** |
| **`v4_mosv_grpo_4cat_top2` (`router_v4_4cat.pt`, Soft Top-2 + Jitter, Seed 1)** | **`1 × 3` (`96` evals)** | **`32 / 0`** | **`37.71`** | **`36.99`** | **`+0.72`** | **`[-2.34, +3.71]`** | **`20 / 12 / 0`** |
| **`v4_mosv_grpo_4cat_top2` (`router_v4_4cat.pt`, Soft Top-2 + Jitter, Seed 2)** | **`1 × 3` (`96` evals)** | **`32 / 0`** | **`38.09`** | **`36.59`** | **`+1.50`** | **`[-2.37, +5.12]`** | **`18 / 14 / 0`** |
| **`v4_mosv_grpo_4cat_top2` (4-Cat Soft Top-2 + Jitter, 3 Seeds Pooled)** | **`3 × 3` (`288` evals)** | **`96 / 0`** | **`39.05`** | **`36.52`** | **`+2.54`** | **`[+0.69, +4.33]`** | **`23 / 9 / 0` (`71.9%` wins, SIGNIFICANT)** |

