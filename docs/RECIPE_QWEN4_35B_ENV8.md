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
11. **Always pass `-np 1` on `llama-server.exe` with `300k` context:** Omitting `-np 1` allocates `n_slots = 4 × 300k = 1.2M` KV tokens, spilling 17 GB into CPU RAM (`5.1 tok/s` instead of `56–58 tok/s`).

---

## 4. v2 (`allclean`, Step 250) Results, Forensic Audit & Stopping Findings

To test scaling clean data + F-19 stability + 3-tier adaptive checkpointing, we built **`train_v2_allclean.jsonl`** (`5,912` rows / `26.05M` words, 100% human fiction, globally deduped, anti-slop filtered, zero 1920s pulp OCR; `78.6%` multi-chapter novel arcs + `21.4%` complete standalone stories; stored in `c:\projects\ll steering  playground\data\qwen4_35b_v2\`) and trained **`250` steps × `65,536` tok/step (`16.38M` tokens)** on A100 80 GB (`213.7 min`, `~45.6 CU`, `75.81 GiB` flat VRAM, zero OOM).

### Verified v2 Metrics (`results/qwen4_35b_v2_env8_sweep.json`)
- **Held-Out Eval (`eval16`, 16 unseen multi-chapter novels):**
  - Base (`0.0%`): `2.4130` (`ppl 11.17`)
  - Step 75 (`8.0%` flat): `2.2799` (`ppl 9.78`)
  - **Step 250 (`8.0%` flat): `2.2633` (`ppl 9.61`, `-1.56 PPL` vs Base; Step 250 beat Step 75 by `-0.17 PPL` after exact `8.0%` calibration).**
- **2-Class Unit-Norm Cosine Router (`[14, 18, 22, 26, 32, 37]`):**
  - `story`: `99.09%–100.00%` · `none`: `95.10%–97.93%` · `hard_neg`: `98.07%–100.00%` (`cos(none, story) = -0.990 to -0.992`).
- **F-19 Internal Forensic Check (Step 250 `steer_qwen4_v2_routed_env8.pt`):**
  - Zero NaNs/Infs, **`0 / 1,536` dead neurons**, exact `||up|| / ||down|| = 1.000` on all 6 layers (per-neuron `u/d ∈ [0.54, 1.34]`), effective rank `13.8–23.1 / 256`, `grad_norm` across 250 steps: `min = 0.0736`, `p50 = 0.3957`, `p95 = 0.6862`, `max = 1.7667` (completely eliminating v1's `11.86` spike).
  - Calibrated envelope: `7.86%–8.10%` mean (`p95 = 10.95%–14.74%`, cosine to base MLP `-0.03` to `+0.06`).
- **GGUF `Q8_0` `shexp` Integrity & Speed (`Vulkan`, `-c 300000 -np 1 -ctk q4_0 -ctv q4_0 -fa on`):**
  - `0` byte diffs on `ffn_gate_inp` / `ffn_gate_inp_shexp`; `0` nonzero entries on non-steered layers; `base_cos = 1.000000` on `0:512`; `inj_cos = 0.99986–0.99999` (`<0.04%` norm error) on `512:768`.
  - Live speed matched Base with zero overhead: **MoSV v2 `56.3–57.2 tok/s`** vs **Base `55.2–56.2 tok/s`**.

### Key Scientific Finding: Thinking OFF vs. Thinking ON (Why v2 Stopped Here)
Controlled A/B tests on identical 3-chapter long-form prompts revealed a sharp split:
1. **With Thinking OFF (`enable_thinking=False`):** **MoSV v2 beat Base** — holding spatial portal logic, the language barrier across all 3 chapters, and grounded stakes cleanly while Base suffered a Ch. 2 spatial-flip bug, language amnesia, and a lyrical-lecture ending.
2. **With Thinking ON (`enable_thinking=True`):** **Base beat MoSV v2** on editorial/numeric scores (`5,523`w crisp modern craft vs MoSV v2's `7,308`w) for three root reasons:
   - **Public-domain style drag:** `75%` of `train_v2_allclean.jsonl` (`19.4M / 26.05M` words) came from 1900s–1960s FadedPage novels. Pure NLL SFT pulled Qwen4-35B's sharp modern voice toward heavier, bleaker, 120-word run-on `and... and...` sentences.
   - **SFT-only ceiling on a strong 35B base:** With Thinking ON, Base `Qwen4-35B-A3B` already resolves plot/continuity inside `<think>` at ~8.5/10 quality. Pure SFT only shifts toward dataset-average prose rather than improving above Base's ceiling.
   - **Thinking-mode mismatch:** MoSV v2 was trained on prose-only turns (no `<think>` blocks), yet `shexp` fires inside `<think>...</think>` too, slightly perturbing Qwen4's reasoning trace and causing occasional phrasing/object slips.

### Saved Artifacts & Next-Generation (`v3`) Direction
- **Kept locally (experts only, `~38 MB` each):** `runs/qwen4_35b_v2_allclean/steer_qwen4_v2_routed_env8.pt` (Step 250), `steer_qwen4_v2_best75_routed_env8.pt` (Step 75), `sft_log.jsonl`, `v2_final_sweep.json`. Large `22 GiB` GGUF builds were deleted to free SSD space (reproducible anytime in ~80s via `mosv.gguf_qwen4_shexp`).
- **For future `v3` to beat Base with Thinking ON:** Replace public-domain NLL SFT with **preference tuning (DPO / KTO)** on Base's own outputs (modern craft `chosen` vs Base's own weak/cliché `rejected`), cap old public-domain prose to `≤15%`, and train/gate MoSV with `<think>` traces so reasoning stays untouched.
