# MoSV v2/v3 RL & Full-Weight SFT Strategy (Post-Audit 2026-12-08)

**Status:** Audited & Updated (`2026-12-08`) — supersedes the earlier `v2_general_span` (`+3.98`) note, which was within single-pass EQ-Bench judge noise (`base.jsonl` swung `33.1–42.0`, SD `2.94`, due to `max_tokens=900` truncating ~17% of judge responses). Under the fixed 3-pass cached-base evaluator (`mosv.eqbench_eval`, `base_mean_cached = 43.04`), all earlier `v2_general_span` dials scored `-0.82` to `-2.39` (95% CIs crossing `0`).

## 1. Training & Evaluation Bugs Found and Fixed (`2026-12-08`)

1. **EQ-Bench Evaluation Noise (`mosv/eqbench_eval.py`):**
   - `max_tokens=3000` (was `900`), all 22 rubric scores required with retry, `3` judge passes averaged per story, `Base` judged once per seed and cached, bootstrap 95% CI reported on paired per-prompt deltas (`base_vs_itself` = `-0.15`, CI `[-2.22, +1.73]`).
2. **GRPO Minibatch Updates & True Reference Anchor (`mosv/grpo.py`):**
   - **Minibatch stepping (`--grad-accum-chunks 4`):** Previously `opt.step()` ran once per entire epoch (`5` epochs = `5` total AdamW steps, keeping `down == 0` throughout epoch 1 so `gate`/`up` received zero gradient). Now steps every `grad_accum_chunks` chunks (~55 steps/epoch) and logs `steps`, `mean_ratio`, `clip_frac`, and `mean_kl`.
   - **Distinct `ref_lp` vs `old_lp`:** `ref_lp` is always computed with `steer.dial = 0.0` (true frozen base model). Online waves compute `old_lp` under the current rollout-generating policy (`behavior_is_base=False`) and run `--online-epochs 2` clipped updates per wave.
   - **Per-sequence length normalization:** Each rollout's token losses are scaled by `1 / (mb_seq_count * len(a_i))` so long stories do not dominate short ones.
3. **Reward Span-Weight Sign & Judge Truncation Safety (`mosv/reward_writing.py`):**
   - `max_tokens >= 2000`, `finish_reason == "stop"` enforced, and `judge_fallback` / zero-advantage tie groups are dropped rather than injecting fake `+0.75 / -0.80 / +0.05` weights.
   - `good_spans` are boosted (`1.5 * |adv|`) **only** when `base_adv > 0` (`0.0` when `base_adv <= 0`).
4. **Full-Weight 2-GPU Trainer (`mosv/full_sft_2gpu.py`):**
   - **Race-free 2-GPU split (`load_split_2gpu`):** Explicit synchronized host-staged `_Cross` transfers eliminate the Windows ROCm `device_map` P2P race (which intermittently yielded `loss = 11.91` and attenuated GPU-0 gradients by ~28%). Matches single-GPU losses and gradients to 5 decimal places.
   - **Kahan-compensated bf16 Adafactor (`KahanAdafactor`):** Pure-bf16 Adafactor at `lr = 1.5e-5` lost ~83% of weight updates to bf16 rounding. A per-parameter bf16 Kahan residual buffer (`~2 GB/GPU`) preserves sub-ulp updates across steps.
   - **Single-example `apply_chat_template(..., enable_thinking=False)`:** No unmasked multi-story packing and no template mismatch between SFT and `llama-server` generation.
   - **Base-model sampler fallback (`mosv/core.py`):** Checkpoints without sampler settings in `generation_config.json` default to `temperature=0.7, top_k=20, top_p=0.8` instead of raw `T=1.0, top_k=0`.

## 2. Commands

### Full-Weight 2-GPU SFT (Diagnostic Baseline — Off-Policy Gutenberg SFT Not Recommended for Instruct)
```powershell
$env:HIP_VISIBLE_DEVICES = "0,1"
python -m mosv.full_sft_2gpu `
  --base-hf "C:\llm\models\qwen3-4b-steer\hf" `
  --data "C:\projects\ll steering  playground\creative data\v4_suite\2_sft\sft_creative_human_eq70.jsonl" `
         "C:\projects\ll steering  playground\creative data\v4_suite\2_sft\sft_general_mix.jsonl" `
  --val-data "C:\projects\ll steering  playground\creative data\v4_suite\5_holdout\sft_creative_val.jsonl" `
  --freeze-embeddings --wiseft-alpha 0.20 `
  --out-dir checkpoints/qwen4b/v4_full_sft `
  --gguf-out checkpoints/qwen4b/v4_full_sft/qwen3_4b_v4_sft_Q8_0.gguf
```

### 1. Build 4-Category Token-Span Creative MoE Router (`80–99%` Unseen Accuracy)
```powershell
$env:MOSV_MODEL = "qwen4b"
python -m mosv.router_creative `
  --v4-dir "C:\projects\ll steering  playground\creative data\v4_suite" `
  --out checkpoints/qwen4b/router_v4_4cat.pt
```

### 2. Span-Weighted 4-Expert Soft Top-2 MoSV GRPO (2-GPU Zero-Spill + Isolated ROCm Worker)
See [`docs/V4_CREATIVE_PIPELINE.md`](V4_CREATIVE_PIPELINE.md) and [`results/creative_v4_4cat_top2_qwen3_4b.json`](../results/creative_v4_4cat_top2_qwen3_4b.json) for the full verified result (**`39.05` vs `36.52` Base = `+2.54`, 95% CI `[+0.69, +4.33]`, `23W / 9L`, `96/96` clean stops**).
```powershell
$env:MOSV_MODEL = "qwen4b"
python -m mosv.grpo `
  --run v4_mosv_grpo_4cat_top2 `
  --prompts "C:\projects\ll steering  playground\creative data\v4_suite\4_rl\rl_prompts_4cat.jsonl" `
  --router checkpoints/qwen4b/router_v4_4cat.pt `
  --router-top-k 2 --router-jitter 0.08 `
  --judge local `
  --torch-hip 0 --memory-share 0.80 `
  --cards 2 --pool-prompts 64 --pool-epochs 3 --grad-accum-chunks 4 `
  --steps 12 --prompts-per-step 16 --online-epochs 2 `
  --max-new 1100 --lr 1.5e-4 --kl-beta 0.06 --save-every 1
```

### 3. Robust Multi-Seed × Multi-Pass EQ-Bench Creative Writing v3 Evaluation
```powershell
$env:MOSV_MODEL = "qwen4b"
python -m mosv.eqbench_eval `
  --name v4_mosv_grpo_4cat_top2 `
  --gguf checkpoints/qwen4b/v4_mosv_grpo_4cat_top2/final.gguf `
  --out checkpoints/qwen4b/v4_mosv_grpo_4cat_top2/eqbench-v3-4096-3seeds `
  --judge local --passes 3 --seeds 3
```
