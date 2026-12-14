# Changes

Every change lands here as it is made — what, and why. Newest first.

---

## 2026-12-13 (night) — Colab G4 / Qwen4-35B-A3B NVFP4 stack: W4A16 trainable experts, Qwen4 loader, self-settling, Linux-safe trainer

- **`mosv/nvfp4.py` (new):** frozen NVFP4 MoE experts that train. Triton W4A16 grouped GEMMs (NVFP4 unpacked to bf16 in registers, fp32 accumulate) for the forward and the input-gradient (no dW: base frozen; same packed weights both ways; nothing saved for backward), host-sync-free routing/schedule, torch reference path. ModelOpt layout verified against `Qwen/Qwen4-35B-A3B` BF16 (layer 12, experts 0/37): 8.4–8.6 % rel. error with low-nibble-first, 141 % otherwise.
- **`mosv/qwen4.py` (new):** loads `RadixArk/Qwen4-35B-A3B-NVFP4` text-only (meta init, shard streaming to GPU, experts → `NVFP4Experts`, 20B-param PLE n-gram table kept as FP8 bytes, vision/MTP skipped, all base params frozen).
- **`mosv/sft_qwen4.py` (new):** single-GPU Linux trainer: fused linear-CE (Liger → CCE → exact chunked), checkpointing only above `--ckpt-above` and only on grad-carrying layers, token-budget steps, fused AdamW, Drive sync, resume.
- **`mosv/self_settle.py` (new):** self-settling layer discovery (gates on all layers + L1, importance = g·‖down‖) + per-layer router audit (story / none / hard-negative) + spaced top-K (default 6 × 256) → `settled.json`.
- **`mosv/sft_experts.py`:** imports on Linux (Windows Job Object / `taskkill` / WDDM caps / ROCm env only where they apply), hidden size read from the model instead of hardcoded 2560, optional pre-built tokenizer for the token cache.
- **`colab/` (new):** `setup_g4.sh`, `probe_g4.py` (kernel correctness + speed, fused CE, real-model e2e), `README.md`.
- **Tests:** `tests/test_nvfp4.py`, `tests/test_qwen4_tiny.py` (tiny random qwen4_moe written in the RadixArk layout: loader reproduces logits, MoSV gradients match, no graph before the first expert layer, self-settle runs) — 10 passed on CPU. Full suite: 121 passed; the 2 failures (`gguf` missing, a tolerance in `test_tiled_frozen_mlp`) fail identically without these changes.
- **GPU verification (`results/probe_l4.json`, Colab L4, `torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`):**
  - Colab default image already includes `sm_120` in `torch.cuda.get_arch_list()` (`sm_75..sm_120`).
  - `NVFP4Experts` Triton W4A16 forward + `dX` backward passed on real CUDA GPU: `fwd_rel_err = 0.00688`, `dX_rel_err = 0.00658` vs torch reference; at `T=2048` (`256 experts × 2048 × 512`, top-8), **`17.36 ms` vs `23.40 ms` BF16 `torch._grouped_mm` (`1.35×` faster at `3.6×` less VRAM)**.
  - Added adaptive `BLOCK_M=128` scheduling for long sequences (`T >= 4096`) in `mosv/nvfp4.py` and hardened `colab/setup_g4.sh` (`HF_XET_HIGH_PERFORMANCE=1`, 120s pip timeouts / wheel-only `cut-cross-entropy` so installs never hang).
  - L4 session stopped cleanly (`Active assignments: 0`, `3347.46` CUs remaining); ready for G4 e2e probe when G4 capacity opens.

---

## 2026-12-13 — Self-Settling Experts (`--layers`), 17× RDNA4 `hipBLASLt` Unlock & Long-Context Speed Squeezes

- **`mosv/sft_experts.py`:**
  - Added `--layers` CLI flag so `Steer` and `SharedGradReducer` support arbitrary self-settled layer placements (e.g. `6×256` on `[14, 17, 21, 29, 32, 34]` instead of hardcoded `(9, 18, 27)`), automatically running frozen prefix Layers `0 .. min(layers)-1` under `torch.no_grad()`.
  - Locked `TORCH_BLAS_PREFER_HIPBLASLT=1` in worker env (unlocks RDNA4 `gfx1201` WMMA Matrix Cores: `7.4 → 127.6 TFLOPS` BF16 on GPU 0 and `115.7 TFLOPS` on GPU 1 — `7.6×` faster end-to-end step time, `1,300–2,300 tgt tok/s`).
  - Added 3 speed squeezes: pin `> 8,192`-token chapters to secondary GPU 0 (`rank0_prefer_above=8192`) to eliminate Display GPU 1 WDDM spikes, skip gradient checkpointing for `T <= 2,048` when `first_grad_layer >= 14`, and adaptive `torch.cuda.empty_cache()` (`reserved > cap_gb - 0.8`).
- **Research validation (`steering_lab/`):** 72-run long-context scaling matrix (`Qwen3-0.6B`, `K=3..6` × 6 width tiers × 3 placements) proved depth beats width at every iso-parameter budget (`6×256` `PPL 29.19` vs hardcoded `3×512` `29.91`), and all top-10 runs were self-settled.

---

## 2026-12-11 (later) — One-command end-to-end verifier `tools/verify_round3.py`

- **`tools/verify_round3.py` (new):** single portable command that rechecks the whole Round-3 setup from any working directory (all paths derived from the file's own location): reward-penalty behavior on real SFT-v3 failure shapes, v8 dataset integrity (streaming stride-sample — contract keys, budget-line coverage, row count vs build_stats), eval `length_fit_stats` on the real comparison JSON, then the full pytest suite. Exit 0 = green. Verified from `C:\Users\mhnda`: **17/17 checks + 119 tests pass**.
- Documented limitation found while writing it: char-level `difflib` at sim≥0.62 catches near-identical/template paragraphs (the actual SFT-v3 bulletin mode) but not deep vocabulary paraphrases — those remain covered by word-level n-gram penalties + judge rubric.

---

## 2026-12-11 — Length-aware Round-3 training setup: length-fit + paragraph-repetition penalties, v8 budget-injected dataset, eval length metrics (CPU-only prep, no GPU used)

- **Diagnosed the weak SFT-v3 writing results** (`results/samples/sft_v3_vs_v2_vs_base_comparison.json`): every rubric dimension still <4/10 vs a published author; Base beats v3 on reader/pacing/task (4.94/4.25/4.06 vs 3.56/3.00/2.88); length control broken in both directions — mid-section drafts at **0.18x** the reference span (553 vs 2,992 words) and full chapters looping into near-identical bulletins to the length cap (reward −4.02). Only **3/8 stories (37.5%)** landed inside a sane length dead zone.
- **`mosv/reward_writing.py`:** added `length_fit_penalty` ([0, 2] on |output/reference word ratio| outside [0.80, 1.30], undershoot penalized harder) and `paragraph_repetition_penalty` ([0, 2.5]: near-duplicate paragraphs via difflib + digit-normalized template-opening loops that word-level 4-grams miss); both wired into `programmatic_penalty(..., ref_words=)` → they now flow automatically into GRPO rewards (`score_group_vs_reference`, used by `mosv/grpo.py`) and the v6 reference comparison path.
- **`mosv/build_sft_v8_length_aware.py` (new):** Round-3 dataset builder — injects an explicit `Target length: approximately N words (±20%)` line into every training prompt derived from its own reference span (skips <100-word references, idempotent), dedupes by id, and upsamples the weak granularities (`MID_SECTION_ONLY`/`TWO_SECTIONS_PARTIAL`/`FULL_CHAPTER`) ×2. Built `data_review/qwen4b/v8_length_aware/`: **17,075 unique rows → 19,697 split rows** (stage1 6,556 + stage2 13,141), budget median 1,591 words. Rows keep the `prompt`+`reference` contract of `mosv.sft_experts --data`.
- **`mosv/eval_novel_v5.py`:** per-row `out_words`/`ref_ratio` + `length_fit_stats()` (mean/median ratio, share inside the dead zone) in every future eval summary — deterministic, no judge calls, backward-compatible with cached scores.
- **Tests:** new `tests/test_length_repetition.py` (12 tests incl. regression checks that the real SFT-v3 bulletin-loop and 553-word drafts are now flagged); full suite **119 passed**.

---

## 2026-12-11 — `T-011` Closed: Round-2 Continual 2-Replica SFT (`874/874` Steps, `33.20M` Tokens), 2-Class Router & `MoSV-Story-Writer-SFT-v3-Q8_0.gguf`

- **Completed Round-2 pure-VRAM 2-Replica SFT (`checkpoints/qwen4b/sft_1exp_ff512_round2`):**
  - Warm-started from Round-1 `steer_sft_final.pt` (`--init-weights`) across all `13,976` intact pure-fiction examples (`33.20M` target tokens, `max_seq = 26,288 <= 26,624`, `0` truncated rows) in `465.6m` (`30.7s`/step, `0` WDDM stalls, `2.71 + 2.76 GiB` final RAM, `replica_max_diff = 0.0e+00`), lowering 48-book unseen `eval_loss` from `2.6032 (ppl 13.51) -> 2.5947 (ppl 13.39)`.
- **Fitted Round-2 sequential 2-class router (`mosv/router_story_2cat.py`) & shipped `MoSV-Story-Writer-SFT-v3-Q8_0.gguf`:**
  - Achieved `98.53 / 98.96 / 99.04 %` (`none`) and `99.01 / 99.62 / 99.50 %` (`story`) unseen held-out answer accuracy (`98.41 %` 3-layer agreement, `0` weak spots), `99.93–100.00 %` `story` on unseen novels, and `100.00 %` `none` across all 3 layers on the 12-item Hard-Negative Jira/code/non-fiction suite.
  - Locked `os.environ.setdefault("MOSV_MODEL", "qwen4b")` and `dry_multiplier = 0.8` in `mosv/eval_novel_v5.py`, eliminating long-chapter loops (`0 / 8` loops) and verifying in blind 3-way evaluation (`results/samples/sft_v3_vs_v2_vs_base_comparison.json`) that **`SFT-v3` beats both `Base Qwen3-4B` (`5W / 3L`, `+1.45` vs `+1.16` Net Reward) and `Round-1 SFT-v2` (`5W / 3L`, `+1.45` vs `+1.31`)**, cutting AI-prose habits by **`-93 %` (`0.10` vs `1.41` Base, `-55 %` vs Round 1's `0.22`)** while lifting Voice (`3.12 -> 3.62 -> 3.81`), Continuity (`2.81 -> 2.88 -> 3.25`), Reader (`3.38 -> 3.56`), Pacing (`2.56 -> 3.00`), and Task Fit (`2.50 -> 2.88`).

## 2026-12-11 — `T-010` Closed & `T-011` Opened: Round-1 SFT + 2-Class Router Shipped, `251.3 GiB` Cleanup, `F-18` Vulkan `q8_0` Fix & Round-2 Continual SFT (`13,976` Examples)

- **Round-1 SFT (`386/386` steps), 2-Class Sequential Router (`mosv/router_story_2cat.py`) & Base Head-to-Head (`results/samples/sft_v2_vs_base_comparison.json`):**
  - Completed Round-1 2-Replica pure-VRAM SFT across all `6,172` intact novel examples (`max_tokens=26624`, `replica_max_diff = 0.0e+00`, `1.96 + 1.97 GiB` worker RAM) with monotonic held-out loss improvement (`3.1015 [ppl 22.23] -> 2.6867 [ppl 14.68]`), aided by proactive `torch.cuda.empty_cache()` around `>13k`-token examples and `13.6 / 13.2 GiB` WDDM allocator caps (`563.5s -> 43.8s` on Step 219).
  - Fitted sequential in-RAM 2-class (`none` vs `story`, `unit_norm=True`) router with the `ff=512` Story Expert ON (`98.90–98.96 %` `none` and `99.48–99.61 %` `story` unseen accuracy, `98.37 %` 3-layer agreement, `100.0 %` `none` on hard-negative Jira/textbook/code/email prompts) and exported `MoSV-Story-Writer-SFT-v2-Q8_0.gguf`.
  - Identified and locked `F-18`: `ROCm` `llama-server` `kv="q4_0"` + `generation_config.json` thinking-mode sampling (`temp=1.0, repeat_penalty=1.0`) caused long-chapter loops on `hy_v3` GGUFs; enforced `Vulkan` `llama-server` + `kv="q8_0"` + Qwen3 non-thinking sampling (`temp=0.75, top_p=0.85, min_p=0.05, repeat_penalty=1.05, presence_penalty=0.2`) in `mosv/eval_novel_v5.py`, achieving **`5W / 3L` vs Base (`+2.48` vs `+0.72` Net Reference Reward), `-96 %` AI-prose habits (`0.07` vs `1.66` Base), Voice `4.38` vs `2.94` (`+1.44`), and Continuity `3.75` vs `2.62` (`+1.13`)**.
- **Repository cleanup, continual `--init-weights` SFT support & Round-2 `Qwen4-35B-A3B` dataset (`mosv/sft_experts.py`, `mosv/curate_novels_round2.py`, `tests/test_sft_experts.py`):**
  - Freed **`251.30 GiB`** of obsolete/archived checkpoints, `_token_cache` directories, superseded `v5_novels` files, and scratch JSONs while preserving the Round-1 winning checkpoint/router/GGUF and Round-1/Round-2 datasets.
  - Added `--init-weights` (warm-start expert weights at `step=0` with fresh `AdamW` & cosine schedule) and `--keep-last-steps` auto-pruning to `mosv/sft_experts.py`, plus regression tests (`tests/test_sft_experts.py`: `108` total tests passing).
  - Curated `1,787` new gold chapters (`21.60/25` mean `Qwen4-35B-A3B` score) across `588` unused novels + `79` short-story collections (`100 %` book-disjoint from Round 1), pruned 5 memoirs/travelogues (`71` rows), verified `13,976` Round-2 + stratified replay rows (`33.20M` target tokens, `max_seq = 26,288 <= 26,624`, `0` truncated rows, `48` book-disjoint unseen eval prompts), and launched Round-2 2-Replica SFT (`T-011`).

## 2026-12-10 — `T-010`: Zero-Offload 26K-Token 2-Replica MoSV Experts SFT (`mosv/sft_experts.py`, `F-17`)

- **Pure-VRAM 26K+ single-card kernel stack (`mosv/sft_experts.py`, `mosv/experts_qwen3.py`):**
  - Added single-expert SFT routing (`Steer(..., force_expert=1)`) for experts-first unified Story Expert training (`classes=["none", "story"]`, `ff=512`, `11.80M` params across Layers `9, 18, 27`).
  - Eliminated `10.27 GiB` of retained autograd logits via immediate per-chunk backward (`streaming_lm_head_ce_backward`, `chunk_size=128`, `74 MiB` peak buffer, `0.00000000` bit-exact bf16 grad match), replaced Python fp32 `Qwen3RMSNorm` + `4× repeat_kv` with C++ `F.rms_norm` + native `enable_gqa=True` SDPA + `_TiledFrozenMLP` (`tile=2048`), and ran prefix Layers `0..8` under `torch.no_grad()`.
  - Verified on the dataset's longest `25,151`-token two-chapter example (`2ed08f14a1_2CH_2_3`): **`12.59 GiB` alloc (`12.67 GiB` reserved, `< 13.50 GiB` display-card cap) in `29.08s`** (down from `400.23s` WDDM paging), and `14.05s` (`1,203` tgt tok/s on 1 card) at `17,418` tokens (`11.17 GiB`), with `save_on_cpu()` RAM offload completely removed.
- **Disk-backed token streaming + `SharedMemory` symmetric 2-Replica trainer (`mosv/sft_experts.py`, `mosv/eval_novel_v5.py`, `docs/SFT_EXPERTS_2REPLICA.md`, `docs/LOCKED_FIXES.md`):**
  - Built multi-core pre-tokenized disk memmap cache (`DiskTokenDataset`, `148 KB` RAM index) + bounded 2-batch CPU `BatchPrefetcher` (`1.48–1.55 GiB` RAM per worker, down from `63 GiB`).
  - Built Windows `OwnedJob`-supervised isolated 2-Replica execution (`HIP_VISIBLE_DEVICES=0` at `15.5 GiB` cap, `HIP_VISIBLE_DEVICES=1` at `13.5 GiB` cap) with calibrated LPT compute-cost load balancing (`wait=0.41–1.73s`), `46–50 ms` `multiprocessing.shared_memory` CPU gradient all-reduce, symmetric `AdamW` updates (`0` weight broadcast), and `replica_max_diff == 0.0` parity enforcement (`1,125–1,415` tgt tok/s).
  - Updated `mosv/eval_novel_v5.py` (`slot_ctx=26624`, dynamic `reference_words`-scaled `max_new`) so long two-chapter evaluations are never cut off prematurely.

## 2026-12-09 — `T-009` (Phase 1): Retire `Qwen3.6-35B-A3B` and Wire `Qwen4-35B-A3B` with Exact LM Studio ROCm Custom Settings

- **Retired `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` across `mosv/reward_writing.py`, `mosv/eqbench_eval.py`, `mosv/grpo.py`, and `tests/test_audit_fixes.py`:**
  - Upgraded `LOCAL_JUDGE_GGUF` to `Qwen4-35B-A3B` (`C:\Users\mhnda\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) running on LM Studio's ROCm `2.86.1` `llama-server.exe` (`--judge local`, `~12.4s` boot, **`97.5 gen tok/s` / `966 prompt tok/s`**, `0.00 GiB` shared-RAM spill) or directly via `lms.exe load qwen4-35b-a3b` on `port 1234` (`--judge lmstudio`).
  - Benchmarked 9 multi-slot configurations and locked the `4.2x` faster zero-spill defaults in `build_qwen4_rocm_cmd`: `--parallel 4 --ctx-size 98304` (`24,576` tokens/slot), `--cache-type-k q8_0 --cache-type-v q8_0`, `--kv-unified` **OFF** (`1.9x` faster `Qwen4` Lightning Indexer scan), `--tensor-split 60,40` (`60 %` headless `ROCm0` / `40 %` display `ROCm1` -> `13.56 / 14.66 GiB` Dedicated VRAM, eliminating the `2.15 GiB` display-GPU shared-RAM spill), plus `--override-tensor per_layer_token_embd.weight=CPU --n-cpu-moe 0 --n-gpu-layers 999 --flash-attn on --kv-offload --load-mode none` and `enable_thinking: false`.
  - Keyed `mosv/eqbench_eval.py` Base score caching to `cache_tag = "qwen4_35b_a3b"` so `Qwen4-35B-A3B` evaluations never mix with legacy `Qwen3.6` cache files.

## 2026-12-09 — `T-008`: 4-Category Token-Span Creative Router, Soft Top-2 Confidence Blending & 2-GPU Zero-Spill GRPO (`21cce2f`, `4503e11`)

- **Polished 1:1 domain-symmetric 4-category token-span router (`mosv/router.py`, `mosv/router_creative.py`):**
  - Replaced noisy 5-way story-level genre routing with 4 orthogonal token-span categories (`none`, `dialogue`, `first_person`, `third_person_narrative`) using `dialogue_spans=True`, `answer_only=True`, and unit-hypersphere cosine-AdamW (`unit_norm=True`), plus streaming per-story disk caching and chat-templated live EQ-Bench routing verification (`F-15`).
  - Enforced exact 1:1 human-to-modern domain symmetry (`600` strict human + `512` contrastive modern Qwen3-4B stories per POV), reaching `80.2–98.4 %` unseen held-out accuracy at Layers 18 & 27 and `99.80–99.99 %` creative-vs-`none` accuracy on live EQ-Bench v3.
- **Soft Top-2 (`SOFTMAX`) router error-recovery & 2-GPU GRPO speed optimizations (`mosv/experts_qwen3.py`, `mosv/gguf_qwen3.py`, `mosv/model.py`, `mosv/llama.py`, `mosv/grpo.py`, `mosv/reward_writing.py`):**
  - Added calibrated Soft Top-2 (`SOFTMAX`, `expert_used_count = 2`, `expert_weights_norm = True`) gating + Phase A router logit jitter (`0.08`) to smoothly blend competing specialists on uncertain tokens, attenuate steering near `none`, and eliminate `Q8_0`-vs-`bf16` router boundary flips during GRPO (`F-16`).
  - Vectorized `Steer._hook` into 2 sync-free static-shape GEMMs (eliminating `bool(mask.any())` and `x[mask]` ROCm stream stalls), switched target logprobs to fused `-F.cross_entropy` at `HEAD_SLICE=1024` with unmasked right-padded causal SDPA and GPU-side metric accumulators, added byte-exact `0.04s` in-place GGUF patching (`gguf_qwen3.patch_inplace`), parallelized multi-GPU `llama-server` boot (`0.15s` health poll), and isolated ROCm PyTorch updates in a `--_gpu-worker` subprocess (`0.00 GiB` shared-RAM spill across 12 waves with 6-slot `24/76` 2-GPU `Qwen3.6-35B-A3B` judging).
- **Robust multi-seed × multi-pass EQ-Bench Creative Writing v3 evaluator & verified flagship run (`mosv/eqbench_eval.py`, `results/creative_v4_4cat_top2_qwen3_4b.json`):**
  - Evaluated `v4_mosv_grpo_4cat_top2` across `3` seeds × `3` judge passes (`576` paired evaluations, all 22 criteria enforced, `max_new=4096`): **`39.05` vs `36.52` Base (`+2.54`, 95 % CI `[+0.69, +4.33]`, statistically significant, `23W / 9L = 71.9 %`, `96/96` clean stops)**, beating Base and the 2-class Top-1 baseline (`+1.37`) on every seed (`+5.38`, `+0.72`, `+1.50`).
  - Exported shipped GGUF (`MoSV-Qwen3-4B-Creative-v4-4Cat-Top2-Q8_0.gguf`, `sha256: aadd222d27090eaae54eef084886b35fbe9cc31dbec01142824ae47250739e8c`), added regression tests (`tests/test_grpo.py`, `tests/test_audit_fixes.py`: `94` tests passing), and updated documentation (`docs/V4_CREATIVE_PIPELINE.md`, `docs/V2_RL_STRATEGY.md`, `docs/V2_NOTES.md`, `docs/LOCKED_FIXES.md`, `docs/README.md`, `results/README.md`).
