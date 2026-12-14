# Zero-Offload 2-Replica MoSV Experts SFT (`mosv/sft_experts.py`)

Locked architecture for long-horizon (`26,624`-token) supervised fine-tuning of MoSV experts on dual 16 GB AMD Radeon RX 9070 XT GPUs under native Windows ROCm, with **zero RAM offload (`save_on_cpu` disabled)**, **zero WDDM paging**, and **`~3.1 GiB` total worker RAM**.

---

## 1. Why Two Synchronized Replicas Beat Layer-Splitting Here

All `6,172` real-novel examples (`data_review/qwen4b/v6_novels/prompts_v6_stage1.jsonl` + `prompts_v6_stage2.jsonl`, `16.0M` target story tokens across `194` novels) were audited with `Qwen3-4B`'s chat template (`enable_thinking=False`):

- **Longest total example:** `25,151` tokens (`id=2ed08f14a1_2CH_2_3`, `8,912` prompt + `16,239` target)
- **Longest target response:** `16,903` tokens (`id=2ed08f14a1_2CH_1_2`, `515` prompt + `16,903` target = `17,418` total)
- **Examples `> 20,480` tokens:** `17` (`TWO_CHAPTERS_TOGETHER`), all `<= 25,151` tokens

After eliminating three major activation memory leaks (Section 2), the **entire `25,151`-token max example fits inside `12.59 GiB` allocated (`12.67 GiB` reserved) on a single 16 GB card in `29.08s`** — leaving `0.83 GiB` spare under the `13.50 GiB` display-card cap and `2.83 GiB` spare under the `15.50 GiB` secondary-card cap. That lets **two full replicas** process independent intact chapters concurrently at ~96–99% dual-GPU overlap without moving `100 MiB` hidden states across PCIe on every forward/backward boundary.

---

## 2. Pure-VRAM 26K+ Kernel Stack (`F-17`)

1. **Streaming Per-Chunk `lm_head` + Cross-Entropy Backward (`streaming_lm_head_ce_backward`, `chunk_size=128`):**
   - Summing chunk losses into a single autograd graph before `.backward()` keeps every chunk's `[chunk, 151936]` fp32 logits tensor alive simultaneously (`10.27 GiB` at `16,903` target tokens).
   - Detaching `128` valid target hidden rows at a time, immediately calling `loss_chunk.backward()`, writing `d_hidden` in-place, and calling `hidden.backward(d_hidden)` drops peak loss scratch memory from **`10.27 GiB` → `74 MiB`** (`0.00000000` bit-exact bf16 gradient match, zero recomputation).
2. **Native C++ `F.rms_norm` + Native GQA SDPA (`install_fast_qwen3_kernels`):**
   - Stock HuggingFace `Qwen3RMSNorm` upcasts `q_proj` `[1, T, 32, 128]` to fp32 in Python, saving three fp32 autograd buffers (`1.18 GiB` at `T=25,151`), and `repeat_kv` duplicates `K` and `V` 4× (`0.78 GiB`).
   - Replacing them with PyTorch C++ `F.rms_norm` and `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)` eliminates **`~2.3 GiB`** of single-layer peak memory and speeds up long-context attention.
3. **Token-Tiled Frozen SwiGLU MLP (`_TiledFrozenMLP`, `tile=2048`):**
   - Tiles `[T, 9728]` SwiGLU projections along sequence tokens so peak MLP scratch stays at `~0.15 GiB` instead of `1.87 GiB` at `T=25,151`.
4. **Frozen Prefix `no_grad` (`Layers 0..8`) + Checkpointed `Layers 9..35` & Final `RMSNorm`:**
   - Because the first trainable MoSV expert sits at Layer `9`, Layers `0..8` run under `torch.no_grad()` (`~25%` faster backward, bit-exact loss and expert gradients), while Layers `9..35` and final `RMSNorm` are checkpointed individually.

---

## 3. Disk-Backed Token Streaming + Shared-Memory 2-Replica Sync

- **Disk Token Cache (`DiskTokenDataset` + `BatchPrefetcher`):**
  - Pre-tokenizes once across multi-core CPU threads into `_token_cache/*.tokens.bin` (`int32` memmap) + a `148 KB` `(N, 3)` index `(offset, seq_len, prompt_len)`.
  - Each replica runs a background CPU `BatchPrefetcher` with a bounded `queue.Queue(maxsize=2)` batches, keeping per-worker RSS flat at **`~1.48–1.55 GiB`** (`~3.1 GiB` total across both workers, down from `63 GiB`).
- **Calibrated LPT Cost Load Balancer (`partition_batch_lpt`):**
  - Splits every global batch by measured single-card runtime `cost(T, R) = 0.14*(T/1e3) + 0.039*(T/1e3)^2 + 0.08*(R/1e3)` and pins the `17` ultra-long `> 20,480`-token rows to Rank 0 (`15.5 GiB` secondary card).
- **Shared-Memory (`SharedGradReducer`) + Symmetric `AdamW` + Windows `OwnedJob`:**
  - Single supervisor (`OwnedJob` `KILL_ON_JOB_CLOSE`) spawns two isolated single-GPU processes (`HIP_VISIBLE_DEVICES=0` and `HIP_VISIBLE_DEVICES=1`).
  - Both ranks write `45 MiB` fp32 expert gradients into `multiprocessing.shared_memory`, lockstep on an 8-byte loopback TCP barrier (`~46–50 ms` sync), apply the identical token-weighted `AdamW` update + `Steer.clamp_norms_()`, and verify **`replica_max_diff == 0.0`** every `--eval-every` steps and at exit.

---

## 4. Verified Benchmarks (Dual RX 9070 XT 16 GB, Native Windows ROCm)

| Test | Sequence / Batch | Peak VRAM (`GPU0 / GPU1`) | Process RAM | Timing & Sync |
|---|---|---|---|---|
| Single-card max total (`2ed08f14a1_2CH_2_3`) | `25,151` tok (`8,912 + 16,239`) | `12.59 GiB` (`12.67 GiB` res, `< 13.5 GiB` cap) | `1.39 GiB` | `29.08s` (`0` paging) |
| Single-card max target (`2ed08f14a1_2CH_1_2`) | `17,418` tok (`515 + 16,903`) | `11.17 GiB` (`11.26 GiB` res) | `1.40 GiB` | `14.05s` (`1,203` tgt tok/s) |
| 2-Replica 3-step benchmark (`48` chapters) | `bs=16`, up to `13,522` tok | `10.16–10.50 / 10.01–10.17 GiB` | `1.55 + 1.55 GiB` | `31.5–32.1s`/step (`1,125–1,415` tgt tok/s), `wait=0.41–1.73s`, `sync=46–50ms`, `max_diff=0.0e+00` |
| Full Round-1 SFT (`6,172` examples, `386/386` steps) | `bs=16`, `max_tokens=26624` (`16.00M` target tok) | `<= 13.6 / 13.2 GiB` WDDM caps + `empty_cache()` | `1.96 + 1.97 GiB` | Monotonic held-out `eval_loss`: **`3.1015 (ppl 22.23) -> 2.6867 (ppl 14.68)`**, `max_diff=0.0e+00` |
| Single-card Round-2 max (`08b59520f7_2CH_ENDGAME`) | `26,288` tok (`9,120 + 17,168`) | `12.85 GiB` (`12.89 GiB` res, `< 13.2 GiB` display cap) | `1.40 GiB` | `31.38s` (`0` paging) |
| Full Round-2 Continual SFT (`13,976` examples, `874/874` steps) | `bs=16`, `max_tokens=26624` (`33.20M` target tok, `0` truncated) | `9.6–12.26 / 9.5–11.21 GiB` (`0` stalls across `7.76h`) | `1.53–2.76 GiB` | 48-book unseen `eval_loss`: **`2.6032 (ppl 13.51) -> 2.5947 (ppl 13.39)`**, `max_diff=0.0e+00` |

---

## 5. Verified Results: Round 1 (`SFT-v2`) & Round 2 (`SFT-v3`) + 2-Class Router vs Base

1. **High-Precision 2-Class (`none` vs `story`) Sequential Router (`mosv/router_story_2cat.py`, Round-2 `SFT-v3`):**
   - Fitted `L9 -> L18 -> L27` sequentially in RAM (`unit_norm=True`) with the Round-2 `ff=512` Story Expert (`steer_sft_best.pt`) active across `6,380` train / `760` unseen held-out texts.
   - Unseen held-out answer accuracy: **`98.53 / 98.96 / 99.04 %` (`none`)** and **`99.01 / 99.62 / 99.50 %` (`story`)** (`98.41 %` 3-layer agreement, `0` weak spots); Live EQ-Bench v3: **`98.93–99.89 %` `story`**; Live `eval_v6_24`: **`99.93–100.00 %` `story`**; 12-item Hard-Negative non-fiction/Jira/code suite: **`100.00 %` `none` across all 3 layers**.
2. **Blind 3-Way Head-to-Head: `Base Qwen3-4B` vs `Round-1 SFT-v2` vs `Round-2 SFT-v3` (`Vulkan + q8_0` KV + `DRY=0.8`, `dial=1.0`, `results/samples/sft_v3_vs_v2_vs_base_comparison.json`):**
   - **Win Record:** `Round-2 SFT-v3` beat **`Base Qwen3-4B` `5W / 3L`** AND beat **`Round-1 SFT-v2` `5W / 3L`** (`0 / 8` loops across all models; clean stops improved `6/8 -> 7/8`, with only the 6,000-word full Lovecraft chapter hitting `length` at `7,308` words).
   - **Net Reference Reward:** `Base` `+1.16` → `Round-1 SFT-v2` `+1.31` → **`Round-2 SFT-v3` `+1.45`**.
   - **AI-Prose Habit Penalty (`0.05` = Real Book):** `Base` `1.41` → `Round-1 SFT-v2` `0.22` → **`Round-2 SFT-v3` `0.10` (`-93 %` AI clichés vs Base, `-55 %` vs Round 1)**.
   - **Rubric Progression (`0–10` vs Real Author):** Voice **`3.12 -> 3.62 -> 3.81`**, Continuity **`2.81 -> 2.88 -> 3.25`**, Reader (`SFT-v2 -> v3`) **`3.38 -> 3.56`**, Pacing **`2.56 -> 3.00`**, Task Fit **`2.50 -> 2.88`**.

---

## 6. Production Commands (Round 1 & Round 2 Continual SFT)

```powershell
# Round 1 (from scratch on v6_novels):
& "C:\Users\mhnda\.venvs\ai-training-rocm-windows\Scripts\python.exe" -m mosv.sft_experts `
  --gpus 0,1 --vram-cap-gpu0 13.6 --vram-cap-gpu1 13.2 `
  --data data_review/qwen4b/v6_novels/prompts_v6_stage1.jsonl data_review/qwen4b/v6_novels/prompts_v6_stage2.jsonl `
  --eval-data data_review/qwen4b/v6_novels/eval_v6_24_long_horizon.jsonl `
  --out-dir checkpoints/qwen4b/sft_1exp_ff512_v2_shm `
  --ff 512 --epochs 1 --batch-size 16 --lr 1.5e-4 --warmup-steps 20 `
  --max-tokens 26624 --eval-every 25 --keep-last-steps 2

# Round 2 (initialized from Round-1 steer_sft_final.pt across v7_novels_round2 + stratified v6 replay):
& "C:\Users\mhnda\.venvs\ai-training-rocm-windows\Scripts\python.exe" -m mosv.sft_experts `
  --gpus 0,1 --vram-cap-gpu0 13.6 --vram-cap-gpu1 13.2 `
  --init-weights checkpoints/qwen4b/sft_1exp_ff512_v2_shm/steer_sft_final.pt `
  --data data_review/qwen4b/v7_novels_round2/prompts_v7_stage1.jsonl data_review/qwen4b/v7_novels_round2/prompts_v7_stage2.jsonl data_review/qwen4b/v7_novels_round2/replay_v6_1500.jsonl `
  --eval-data data_review/qwen4b/v7_novels_round2/eval_v6_v7_long_horizon.jsonl `
  --out-dir checkpoints/qwen4b/sft_1exp_ff512_round2 `
  --ff 512 --epochs 1 --batch-size 16 --lr 1.0e-4 --warmup-steps 30 `
  --max-tokens 26624 --eval-every 50 --keep-last-steps 2
```
