# Verified Production Recipe: `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf`

**Date:** 2026-12-14  
**Base Model:** `Qwen/Qwen3-4B-Instruct-2507` (`Q8_0` GGUF base, `4.33 GB` exported `hy_v3` GGUF)  
**Architecture:** `6 × 256` MoSV SwiGLU Story Expert on self-settled layers **`[14, 17, 21, 29, 32, 34]`** (`11.80M` trainable expert params = `0.29%` of `4.022B` Base + `30.7K` router params) + 2-class linear router (`['none', 'story']`, `top_k = 1`).  
**Final Calibration:** **Flat `8.0%` `||Expert(x)|| / ||Base MLP(x)||`** across all 6 steer layers (`L14: 8.00%`, `L17: 8.20%`, `L21: 8.57%`, `L29: 8.21%`, `L32: 8.28%`, `L34: 8.22%`, `p95 <= 29.9%`).

---

## 1. Training Dataset (`7,600` Clean Rows, `20.49M` Seq Tokens / `10.34M` Target Tokens)
1. **`train_r2_modern_craft.jsonl` (`7,000` rows, `avg 981.6w`, `6.87M` words):** `2,500` `human_writingprompts` + `1,500` `human_se_craft` + `1,000` `local_modern_scifi_drama` + `2,000` `v8_novel_replay` (see `data_review/qwen4b/sft_v4_r2_modern_craft/build_stats.json`).
2. **`deepseek_600_master_craft_rl.jsonl` (`600` rows, `avg 1,851w`, `~1.11M` words):**
   - `300` unique step-by-step walkthroughs based on 8 authoritative fiction-writing playbooks (`WRITING_PLAYBOOKS.md`).
   - `300` diverse mid-story & revision craft cases (Chapter 2, Midpoint, Dark Night, Finale, Change Character, Change World Rule, Make More Engaging, Mid-Story Directive, Dialogue Subtext Rewrite, POV Flip).
   - Audited: `600/600` unique, `0` cutoffs, `0` short `<400w`, `0` loops (`rep4 > 0.08`), `0` refusals.

---

## 2. Training Stage (Colab NVIDIA A100-SXM4-80GB, `41.4 min`, `~8.1 CU` / `~$0.81`)
Trainer: [`mosv/sft_qwen3_cuda.py`](../mosv/sft_qwen3_cuda.py) (Liger-Kernel Triton `LigerSwiGLUMLP` + `LigerRMSNorm` + `LigerRoPE` + `LigerFusedLinearCrossEntropyLoss` + pure C++ FlashAttention-2 `is_causal=True` + `AdamW(fused=True)`).

```bash
python3 mosv/sft_qwen3_cuda.py \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --data data_review/qwen4b/sft_v4_r2_modern_craft/train_r2_modern_craft.jsonl \
         data_review/qwen4b/story_playbooks/deepseek_600_master_craft_rl.jsonl \
  --eval-data data_review/qwen4b/v6_novels/eval_v6_24_long_horizon.jsonl \
  --out-dir out_v5 \
  --layers 14,17,21,29,32,34 \
  --ff 256 \
  --epochs 1 \
  --batch-size 16 \
  --lr 2e-4 \
  --warmup-steps 25 \
  --anchor-beta 0.50 \
  --down-scale 0.06 \
  --max-mlp-ratio 0.08 \
  --max-tokens 20480 \
  --eval-every 100
```

**Observed Convergence:**
- `step 0`: `eval_loss = 3.0999` (`ppl = 22.20`)
- `step 100`: `eval_loss = 2.7183` (`ppl = 15.15`)
- `step 200`: `eval_loss = 2.7050` (`ppl = 14.95`)
- `step 300`: `eval_loss = 2.6997` (`ppl = 14.88`)
- `step 400`: `eval_loss = 2.6972` (`ppl = 14.84`)
- `step 475`: **`eval_loss = 2.6965` (`ppl = 14.83`)** — monotonic convergence, zero NaNs, `57.4 / 79.3 GiB` VRAM, `8,000–11,200 seq tok/s`.

*(Note: Future runs automatically enforce `--max-mlp-ratio 0.08` inline via `Steer.project_envelope_()` after every optimizer step so training natively stays at `8.0%` without needing post-hoc rescaling.)*

---

## 3. Router Attachment & Flat `8.0%` Envelope Calibration
1. Attach the verified 6-layer 2-class router (`['none', 'story']`) from `checkpoints/qwen4b/sft_v4_self_settled_6x256/steer_routed_2cat.pt`.
2. Measure true per-layer `||Expert(x)|| / ||Base MLP(x)||` with `steer.measure_envelope(model, cal_ids, expert_idx=1)` across 3 diverse fiction prompts and scale each layer's `down` projection to an exact **flat `8.0%`**:

| Layer | Pre-Lock Ratio | Scale Factor | Locked Ratio (Mean / P95) |
|---:|---:|---:|---:|
| **L14** | `9.72%` | `0.8230` | **`8.00% / 22.86%`** |
| **L17** | `15.86%` | `0.5044` | **`8.20% / 16.51%`** |
| **L21** | `10.92%` | `0.7326` | **`8.57% / 24.49%`** |
| **L29** | `8.75%` | `0.9143` | **`8.21% / 28.95%`** |
| **L32** | `9.45%` | `0.8466` | **`8.28% / 29.93%`** |
| **L34** | `14.18%` | `0.5642` | **`8.22% / 16.01%`** |

3. Export to `hy_v3` GGUF via `mosv.gguf_qwen3.build(base_gguf, out_gguf, steer.to_moe())`.

---

## 4. Verification Summary
- **Systematic `0% → 10%` Sweep (`3` prompts / `7` turns, `0–100` rubric):**
  - Base (`0%`): `53.8 / 100` (`9` slop hits, `2/7` dialogue)
  - **`SFT-v5 @ 8.0%` Flat:** **`78.2 / 100` (`+24.4` over Base, `2` slop hits, `5/7` dialogue, `0` essay collapse, `c4 = 0.016, r4 = 0.005`)**
- **3-Story / 13-Chapter Full Stress Test (`450` tokens/turn):**
  - Zero copy-paste (`c4 <= 0.017`), zero repetition (`r4 <= 0.009`), zero essay collapse (`0`), dialogue on `12/13` chapters, zero world-flips/anachronisms, 100% factual clue continuity across a 4-chapter murder mystery.
- **User Blind Verification in LM Studio:** Approved ("OK IT DID WORK").

## 5. Recommended Inference Settings (LM Studio / `llama.cpp`)
- `temperature = 0.75` · `top_k = 15` · `top_p = 0.95` · `repeat_penalty = 1.05`
