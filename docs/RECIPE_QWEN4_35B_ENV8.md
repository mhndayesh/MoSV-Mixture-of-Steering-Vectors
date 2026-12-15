# Recipe: `Qwen4-35B-A3B` MoSV Story Writer (`Env8`, NVFP4 Training → `Q4_K_M` GGUF)

Complete, verified recipe for training MoSV steering experts on **`Qwen4-35B-A3B`** (`35B` total / `3B` active sparse MoE, 40 active layers `[GDN, GDN, GDN, QSA] × 10`, 4-stream hyper-connections, 256 routed experts `ff=512` + 1 gated shared expert `ff=512`, PLE n-gram table at layer 1) and exporting cleanly to **LM Studio (`qwen4exp` `UD-Q4_K_M` GGUF)**.

---

## 1. Locked Architecture & Results

| Property | Value |
| :--- | :--- |
| **Base Training Checkpoint** | `RadixArk/Qwen4-35B-A3B-NVFP4` (`--ple-device cpu`, `22.25 GiB` GPU weights) |
| **Self-Settled Layers (`K=6`)** | **`[14, 18, 22, 26, 32, 37]`** (`100%` `linear_attention` GDN layers; `14, 18, 22, 26` sit immediately before QSA layers `15, 19, 23, 27`; `min_layer = 14` skips `0..13` from autograd) |
| **Trainable Params** | `6 × (3 × 256 × 2048)` = **`9.44M`** (`0.31%` of 3B active, `0.027%` of 35B total) |
| **Runtime Envelope** | **`8.0%` flat** (`--max-mlp-ratio 0.08`, balanced `sqrt(scale)` on `up` & `down`) |
| **Training Schedule (A100 80 GB)** | `150` steps × `65,536` target tok/step (`9.83M` tokens), `max_tokens = 10,240`, `ckpt_above = 3,072`, `lr = 2e-4 → 2e-5` cosine, `loss = cce` (`1,592–1,870 seq tok/s`, `75.81 GiB` flat VRAM, `112.1 min`, `~23 CU`) |
| **Held-Out 24-Book Long-Form Eval** | Base `2.3639` (`ppl 10.63`) → **`2.2127` (`ppl 9.14`, `-1.49 PPL`)**; 12-book calibrated `8.0%` flat: `10.75 → 9.48` |
| **2-Class Cosine Router (`none` vs `story`)** | `99.1%–99.97%` story · `97.2%–98.5%` none · `97.3%–100.0%` hard-neg (`results/qwen4_35b_env8_sweep.json`) |
| **GGUF Export (`mosv/gguf_qwen4_shexp.py`)** | `expert_count = 256` untouched, `expert_shared_feed_forward_length: 512 → 768` (`Q8_0`, `+67 MB`, `--shexp-gate-comp 1.0`, Shard 2 hard-linked at `0` extra disk space) |
| **LM Studio Live Performance** | **Vulkan**, `300k+` context, `Q4_0` KV + Flash Attention On → **`50–66 tok/s`**, `391` on `17*23`, ~5,100-word zero-loop 3-chapter novel arcs |

---

## 2. Exact Commands

```bash
# 1. Build audited long-form multi-chapter dataset (16.6M words, 2,600 train / 24 book-disjoint eval)
python tools/build_qwen4_longform_dataset.py

# 2. (Optional) 40-layer self-settling discovery + router audit on Colab A100/G4
python -m mosv.self_settle --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --data data_review/qwen4_35b/train_longform_v1.jsonl \
  --none-data data_review/none_200.jsonl --ple-device cpu \
  --k 6 --ff 256 --min-gap 4 --min-layer 2 --out results/qwen4_35b_settled.json

# 3. Full MoSV SFT on A100 80GB / G4 96GB (always run 3 short ~5-min audited tests first!)
python -m mosv.sft_qwen4 --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --data data_review/qwen4_35b/train_longform_v1.jsonl \
  --eval-data data_review/qwen4_35b/eval_longform_v1.jsonl \
  --out-dir runs/qwen4_35b_env8 \
  --layers 14,18,22,26,32,37 --ff 256 --max-mlp-ratio 0.08 \
  --tokens-per-step 65536 --max-steps 150 --lr 2e-4 --warmup-steps 10 \
  --max-tokens 10240 --ckpt-above 3072 --loss cce --ple-device cpu

# 4. Export Q4_K_M GGUF for LM Studio (100% local, ~45s, 0 extra disk for Shard 2 PLE)
python -m mosv.gguf_qwen4_shexp \
  --src "C:\Users\mhnda\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --out-dir "C:\Users\mhnda\.lmstudio\models\local\MoSV-Qwen4-35B-A3B-Story" \
  --steer-ckpt runs/qwen4_35b_env8/steer_qwen4_routed_env8.pt \
  --shexp-gate-comp 1.0
```

---

## 3. Tricks & Pitfalls We Hit (Read Before Future Runs!)

### Data Pitfalls
1. **Always audit raw datasets before tokenizing:**
   - FadedPage (`train_fadedpage_fiction_v1.jsonl`) had raw Python author `dict` metadata leaked into every `prompt`, and uncapped juvenile series (*Bobbsey Twins*, *Tom Swift*) dominated row counts.
   - WritingPrompts curated (`train_wp_curated_v1.jsonl`) still had `*Edit v2*` / `"free on my sub :)"` Reddit footers in `23.7%` of endings.
   - 1920s Pulp OCR (`train_pulp_stories_*.jsonl`) had `77.4%` broken endings, dropped drop-caps, and 1920s magazine ads glued to story tails — **quarantined**.

### Training & Kernel Pitfalls
2. **`--ple-device cpu` is mandatory on 80 GB GPUs:** Putting the 20 GB FP8 PLE n-gram table on GPU wastes `19.1 GiB` VRAM (`41.34 → 22.25 GiB`). Because PLE is a frozen Layer-1 index lookup with zero backward graph, keeping it on CPU costs `< 1 ms/seq` and unlocks `10K+` token sequences on A100 80 GB.
3. **Use `--loss cce` on 248K vocab:** `cut_cross_entropy` (`98.8 ms`, `0.07 GiB`) beat both `liger` (`104.8 ms`, `0.12 GiB`) and `chunked` (`122.7 ms`, `5.72 GiB`).
4. **Never call `.item()` inside a forward hook:** `Steer._hook` originally called `float(ratio.mean().item())`, causing 48 CUDA stream sync stalls per step; fixed via detached GPU tensors materialized once per step in `Steer.sync_envelope_ratios()`.
5. **`RadixArk/Qwen4-35B-A3B-NVFP4` omits `chat_template.jinja`:** `mosv/qwen4.py` now falls back cleanly to ChatML so `apply_chat_template` never crashes.
6. **Pass `use_cache=True` during `model.generate()`:** `mosv.qwen4` sets `tcfg.use_cache = False` for training; forgetting `use_cache=True` in eval scripts makes generation `10×` slower.
7. **SwiGLU `up/down` gauge collapse (F-19):** Scaling *only* `down` in `project_envelope_()` caused `||up|| = 15.23` vs `||down|| = 0.002` (`max|down| = 1e-5`, below `fp16` normal floor) and `grad_norm 0.28 → 11.86`. Fixed permanently by scaling **both `up` and `down` by `sqrt(scale)`** + lossless `Steer.rebalance_()` before any export.

### `llama.cpp` / LM Studio GGUF Pitfalls (F-20)
8. **`llama.cpp` `qwen4exp` rejects `expert_count != 256`:** Both `expert_count = 257` and `258` produced corrupted output even with **all-zero extra experts and all-zero router rows** (and 0 binary mismatches across all 911 original tensors) on both Vulkan and CPU. Keep `expert_count = 256` untouched and expand `ffn_*_shexp` (`512 → 768`, `Q8_0`) instead.
9. **Use `--shexp-gate-comp 1.0`, not `2.0`:** `2.0` slightly over-steered (occasional sci-fi/post-apoc drift at `temp = 1.0`), whereas `1.0` stayed strictly `≤ 8.0%` and produced crisp, grounded ~5,100-word 3-chapter novels.
10. **Check LM Studio's runtime backend (Vulkan vs ROCm):** New local GGUFs in LM Studio can default to **ROCm** (`28.8 tok/s`, `4×37k` slots) instead of **Vulkan** (`60–68 tok/s`, `338k` context). Switching to **Vulkan** immediately restores full Base speed, and `KV Cache = Q4_0` + Flash Attention works 100% cleanly on Qwen4-35B-A3B.
