# Docs

## Start here

| Doc | For |
|---|---|
| **[RECIPE_SFT_V5_ENV8.md](RECIPE_SFT_V5_ENV8.md)** | **Current production recipe:** `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf` (`6×256`, `[14,17,21,29,32,34]`, flat `8.0%` runtime envelope, Colab A100 + LM Studio settings) |
| **[STEERING_ENVELOPE_LAW.md](STEERING_ENVELOPE_LAW.md)** | **Universal MoSV Steering Envelope Law:** why `||down||_F` caps alone fail, hard runtime `project_envelope_()` projection, and the `0% → 10%` sweep peaking at `8.0%` flat (`78.2` vs `53.8` Base) |
| **[../colab/README.md](../colab/README.md)** | **NVIDIA CUDA / Colab Stack:** A100 Liger-Kernel + FlashAttention-2 Qwen3-4B trainer (`mosv/sft_qwen3_cuda.py`) & Blackwell G4 NVFP4 Qwen4-35B-A3B trainer (`mosv/sft_qwen4.py`) |
| **[SFT_EXPERTS_2REPLICA.md](SFT_EXPERTS_2REPLICA.md)** | **AMD ROCm Windows Stack:** Zero-offload 2-Replica long-horizon (`26,624`-token) MoSV Experts SFT (`mosv/sft_experts.py`, `TORCH_BLAS_PREFER_HIPBLASLT=1`) |
| **[QUICKSTART.md](QUICKSTART.md)** | Make your own MoSV model: 11 steps, from setup to gate, training, router tune, and test |
| **[ROUTER_PIPELINE.md](ROUTER_PIPELINE.md)** | Train a router on large labeled data (worked example: MoSV-Qwen3-4B-Coder) |
| **[V4_CREATIVE_PIPELINE.md](V4_CREATIVE_PIPELINE.md)** | 4-category token-span creative router (`none`, `dialogue`, `first_person`, `third_person_narrative`), Soft Top-2 gating, and on-policy GRPO |
| [LOCKED_FIXES.md](LOCKED_FIXES.md) | Mistakes made, what fixed each, and the test or guard that stops it from coming back |
| [../paper/mosv.md](../paper/mosv.md) | **Latest authoritative paper** (archived earlier versions in `paper/archive/` are marked **REDACTED BY AUTHOR**) |
| [../results/README.md](../results/README.md) | Measured numbers, one file per run or test, and which doc cites each |
| [../release/README.md](../release/README.md) | Model cards: results, limits, and how to run each released model |

History: [history/](history/README.md). How the earlier models were made, true when written. Those pages name code
that is no longer on `main`.

## Versions

The current-method releases are `MoSV-Qwen3-4B` and `MoSV-Gemma-4-12B` (seven general/engineering topics each, trained
and released 2026-12-02) and `MoSV-Qwen3-4B-Writing` (seven creative-writing topics on 44,718 pairs, released
2026-12-06). MoSV-Gemma-4-12B (new: Google's QAT Q4_0 file, seven topics) is not
MoSV-Gemma-4-12B-v6.0.1 (older: Q4_K_M, three topics).

| Version | Base model | What it was | Status | Doc |
|---|---|---|---|---|
| v1-v3 | Qwen3-4B | one fixed steering vector per topic, trained by RL; a router picks one per prompt | history; the v3 vectors are on Hugging Face at `mhndayesh/mosv` | [history/PROGRESS.md](history/PROGRESS.md) |
| v4 | Qwen3-4B | the v3 vectors distilled into expert layers inside one GGUF, picked per token | released earlier, on Hugging Face at `mhndayesh/mosv` | [history/V4_MOE.md](history/V4_MOE.md) |
| v5 | Bonsai-4B (1-bit) | RL straight into the GGUF experts, one engineering expert | research, finished 2026-11-26 | [history/V5_BONSAI.md](history/V5_BONSAI.md) |
| v6.0 | Gemma 4 12B | v5's RL moved to Gemma | failed: no gain | [history/V6_GEMMA.md](history/V6_GEMMA.md) sections 1-5 |
| v6.0.1 | Gemma 4 12B | headroom gate, yes/no checks, supervised "tell, check, train" | released 2026-11-27: `mhndayesh/MoSV-Gemma-4-12B-v6.0.1` | [history/V6_GEMMA.md](history/V6_GEMMA.md) sections 6-8 |
| v6.0.1 on Qwen3-4B | Qwen3-4B | the v6.0.1 method with debugging and system-design experts | released 2026-12-01: `mhndayesh/MoSV-Qwen3-4B-v6.0.1` | [history/QWEN3_4B_V6_0_1.md](history/QWEN3_4B_V6_0_1.md) |
| MoSV-Qwen3-4B-Coder | Qwen3-4B | the first run of the router pipeline (none, debugging, performance, security) and training on finished answers | released 2026-12-02: `mhndayesh/MoSV-Qwen3-4B-Coder` | [ROUTER_PIPELINE.md](ROUTER_PIPELINE.md), [card](../release/MoSV-Qwen3-4B-Coder/README.md) |
| MoSV-Qwen3-4B (7 topics) | Qwen3-4B | the current method: an 8-class router from the pipeline, fitted with a run's own answers; seven experts; a router tune after the experts; second version of the performance rules. The gate before the answers was built later and run for this model only after it was trained (`../TICKETS.md` T-006) | released 2026-12-02: `mhndayesh/MoSV-Qwen3-4B` | [card](../release/MoSV-Qwen3-4B/README.md), [numbers](../results/mosv_qwen3_4b.json), [QUICKSTART.md](QUICKSTART.md) |
| MoSV-Gemma-4-12B (7 topics) | Gemma 4 12B | the same method and topics, trained on Google's own 4-bit GGUF. It passes the guard less often than base Gemma (241 against 252 of 286 answers). The gate was run for this model only after it was trained | released 2026-12-02: `mhndayesh/MoSV-Gemma-4-12B` | [card](../release/MoSV-Gemma-4-12B/README.md), [numbers](../results/mosv_gemma4_12b.json), `../TICKETS.md` T-005 |
| MoSV-Qwen3-4B-Writing (7 creative topics + `none`) | Qwen3-4B | 44,718-pair creative-writing scale run (2,795 steps): uncovered prompt-only `none` router weight skew (F-14) and cubic Qwen3 SwiGLU norm growth (F-13); merged `general_story + story -> story`, fitted routers sequentially in RAM (`87.9 %` 3-layer agreement-and-right), and verified 27 / 27 natural stops with norm-bounded experts | released 2026-12-06: `mhndayesh/MoSV-Qwen3-4B-Writing` | [card](../release/MoSV-Qwen3-4B-Writing/README.md), [numbers](../results/writing_qwen3_4b.json), [LOCKED_FIXES.md](LOCKED_FIXES.md) F-13 & F-14 |
| MoSV-Qwen3-4B-Creative-v4-4Cat-Top2 (`none`, `dialogue`, `first_person`, `third_person_narrative`) | Qwen3-4B | Clean `v4_suite` on-policy span-weighted GRPO (`1,024` rollouts) with 1:1 domain-symmetric token-span routing (`80.2–98.4 %` unseen L18/L27 accuracy), Soft Top-2 (`SOFTMAX`, `expert_used_count=2`) confidence blending + Phase A router jitter, and 2-GPU zero-spill `Qwen3.6-35B-A3B` judging: **`39.05` vs `36.52` Base (`+2.54`, 95% CI `[+0.69, +4.33]`, `23W / 9L`, `96/96` clean stops across `576` paired EQ-Bench v3 evals)** | verified & shipped locally 2026-12-09: `MoSV-Qwen3-4B-Creative-v4-4Cat-Top2-Q8_0.gguf` | [V4_CREATIVE_PIPELINE.md](V4_CREATIVE_PIPELINE.md), [numbers](../results/creative_v4_4cat_top2_qwen3_4b.json), [LOCKED_FIXES.md](LOCKED_FIXES.md) F-15 & F-16 |
| MoSV-Story-Writer-SFT-v3 (`none`, `story`, `ff=512`, Round 1 + Round 2) | Qwen3-4B | Long-horizon (`26,624`-token) pure-VRAM 2-Replica SFT across `6,172` Round-1 + `13,976` Round-2 real-novel chapters/sections (`49.2M` cumulative target tokens, 48-book `eval_loss` `2.6032 -> 2.5947`, `ppl 13.39`) + sequential in-RAM 2-class router (`98.96–99.62 %` unseen accuracy, `100 %` `none` on hard-negative Jira/code/non-fiction): **`5W / 3L` vs Base AND `5W / 3L` vs Round-1 SFT-v2 (`+1.45` vs `+1.31` v2 vs `+1.16` Base Net Reward), `-93 %` AI-prose habits (`0.10` vs `1.41` Base), Voice `3.12 -> 3.62 -> 3.81`, Continuity `2.81 -> 2.88 -> 3.25`** | Round 1 (`SFT-v2`) & Round 2 (`MoSV-Story-Writer-SFT-v3-Q8_0.gguf`) shipped locally 2026-12-11 | [SFT_EXPERTS_2REPLICA.md](SFT_EXPERTS_2REPLICA.md), [numbers](../results/samples/sft_v3_vs_v2_vs_base_comparison.json), [LOCKED_FIXES.md](LOCKED_FIXES.md) F-17 & F-18 |
| **MoSV-Story-Writer-SFT-v5-Env8** (`none`, `story`, `6×256` on `[14,17,21,29,32,34]`) | Qwen3-4B | **Current production milestone:** `11.80M` (`0.29%`) SwiGLU story expert trained on `7,600` modern craft + 600 audited playbook rows (`A100-80GB`, `41.4 min`, `eval_loss 3.0999 -> 2.6965 / ppl 14.83`), locked to exact flat **`8.0%`** runtime `\|\|Expert\|\| / \|\|Base MLP\|\|` (`78.2 / 100` vs `53.8` Base `+24.4`, `9 -> 2` slop hits, `2/7 -> 5/7` dialogue, zero copy/rep loops across 13-chapter stress test) | **verified & shipped locally 2026-12-14:** `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf` | [RECIPE_SFT_V5_ENV8.md](RECIPE_SFT_V5_ENV8.md), [STEERING_ENVELOPE_LAW.md](STEERING_ENVELOPE_LAW.md), [paper](../paper/mosv.md), [sweep JSON](../results/sft_v5_envelope_sweep.json) |

Latest overview and benchmark summary: [../README.md](../README.md).
