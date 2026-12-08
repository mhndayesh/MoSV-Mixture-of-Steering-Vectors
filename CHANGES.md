# Changes

Every change lands here as it is made — what, and why. Newest first.

---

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
