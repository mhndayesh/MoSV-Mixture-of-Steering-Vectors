# Archive Manifest (`2026-12-08`)

This directory holds superseded or broken runs, routers, and intermediate files archived during the `2026-12-08` repository cleanup so `checkpoints/qwen4b/` and `data_review/qwen4b/` stay tidy and contain only verified, working models and datasets.

Nothing was deleted without record; every archived artifact and the exact reason it was archived is documented below.

## 1. Archived Routers (`qwen4b_broken_and_superseded/`)
- **`router_nov30_coder_only.pt`** (formerly `checkpoints/qwen4b/router.pt`):
  - Fitted on `['none', 'debugging', 'system_design']` (November 30 coding run). When projected onto `['none', 'story']`, it routed `99.4%–99.9%` of creative-writing tokens to `none`. Replaced by `router_v4_creative.pt` (`['none', 'story']`, `99.0–99.98%` unseen accuracy) and `router_v4_4cat.pt` (`['none', 'dialogue', 'first_person', 'third_person_narrative']`).
- **`router_v4_5cat.pt`** & **`data_review_superseded/router_v4_5cat/`**:
  - Story-level 5-category genre split (`39–57%` unseen token accuracy) caused by overlapping POV/dialogue/genre axes and assigning one label to mixed dialogue+narration stories. Replaced by token-span `router_v4_4cat.pt`.

## 2. Archived Pre-Audit `v2` & CPT Runs (`qwen4b_broken_and_superseded/`)
- **`full_cpt_stage1`**, **`prompt_cpt_stage1`**, **`dial_sweep_4096`**, **`v2_general_span`**, **`v2_pipe_*`**, **`v2_fix_*`**:
  - Trained prior to the `2026-12-08` audit before fixing: (a) LitBench/Reddit training contamination, (b) the coding-router mismatch, (c) 1-step-per-epoch GRPO updates, (d) negative-advantage `good_spans` sign flip, (e) 2-GPU `device_map` P2P race, and (f) 900-token single-pass EQ-Bench judge truncation.

## 3. Archived Diagnostic / Superseded `v4` Runs (`qwen4b_broken_and_superseded/`)
- **`v4_pure_grpo`**: Aborted at step 0 when OpenRouter wallet credits hit HTTP 402 before any gradient update.
- **`v4_mosv_grpo_clean`**: First audited RL run (`+1.20` across 2 seeds × 3 passes, `64/64` stops), superseded once the coding-router mismatch (`0.3%` active story tokens) was discovered and fixed in `v4_mosv_grpo_routed` (`99.2%` active story tokens, `+2.05` 2-seed / `+1.37` 3-seed, `21W / 11L`).
- **`v4_full_sft`**, **`v4_wiseft_a20`**, **`v4_wiseft_a30`**, **`v4_wiseft_a45`**: Race-free 2-GPU full-weight off-policy SFT on public-domain Gutenberg + Dolly/OASST2 (`val_loss` `3.1612 -> 2.5754`). Archived because 19th-century off-policy SFT monotonically lowered modern EQ-Bench v3 (`35.98 -> 31.63 [-4.34] -> 29.86 [-6.12]`).


---

# Repository Cleanup Manifest (`2026-12-14`)

Cleaned the active repository so only the latest production stack (**`MoSV-Story-Writer-SFT-v5-Env8`**, AMD ROCm + NVIDIA CUDA A100/Blackwell G4 trainers, `hy_v3` GGUF export, `paper/mosv.md`, and active tests) remains at top level. All superseded files were moved with `git mv` (preserving full git history):

- **`archive/mosv_legacy/`**: 28 superseded `mosv/*.py` modules (earlier v1–v4 GRPO, Gemma-4, Bonsai, 7-topic pipelines, old novel curators).
- **`archive/router_data_legacy/`** & **`archive/examples_legacy/`**: Earlier 7-topic router data builder and example topic configs.
- **`archive/docs_legacy/`**: Earlier docs (`QUICKSTART.md`, `ROUTER_PIPELINE.md`, `STEERING_RESEARCH_2026-12.md`, `V2_NOTES.md`, `V2_RL_STRATEGY.md`, `V4_CREATIVE_PIPELINE.md`, `docs/history/`, `docs/img/`).
- **`archive/paper_legacy/`**: Dec-02 7-topic `make_figures.py` and `paper/figures/` (superseded earlier paper drafts remain in `paper/archive/` marked **REDACTED BY AUTHOR**).
- **`archive/results_legacy/`**: Earlier `v4`, `v5`, `v6.0.1`, Dec-02 7-topic, `creative_v4`, and `SFT-v2/v3` result files and samples.
- **`archive/release_legacy/`**: Earlier model cards (`MoSV-Gemma-4-12B*`, `MoSV-Qwen3-4B`, `MoSV-Qwen3-4B-Coder`, `MoSV-Qwen3-4B-v6.0.1`, `mosv_hf_README.md`).
- **`archive/tools_legacy/`**: Earlier `eval_sft_v4_vs_cached.py` and `verify_round3.py`.
- **`archive/tests_legacy/`**: 11 unit test files targeting archived legacy modules.
