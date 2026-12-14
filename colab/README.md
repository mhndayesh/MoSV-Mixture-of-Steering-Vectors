# MoSV on Colab G4 — Qwen4-35B-A3B (NVFP4)

Hardware target: Colab **G4 = NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, compute capability `sm_120`**
(workstation Blackwell: FP4/FP8 tensor cores via `mma.sync`, no `tcgen05`/TMEM, ~99 KB shared memory per SM).

Base weights: [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) — ModelOpt, routed
experts NVFP4 (group 16, FP8 scales), everything else BF16, PLE n-gram table FP8. ~19 GB of text weights + 20 GB FP8
n-gram table on the GPU.

## Stack (what runs where)

| Part | Code | Kernel on sm_120 |
| :--- | :--- | :--- |
| 256 routed experts × 40 layers (frozen) | `mosv/nvfp4.py` `NVFP4Experts` | Triton W4A16 grouped GEMM: NVFP4 unpacked to bf16 in registers, fp32 accumulate; backward = dX only from the same packed weights |
| Loader (meta init, shard streaming, FP8 PLE, no vision/MTP) | `mosv/qwen4.py` | — |
| 30 Gated-DeltaNet layers | HF `qwen4_moe` | `flash-linear-attention` Triton (`chunk_gated_delta_rule`) if installed, torch fallback otherwise |
| 10 QSA layers | HF `qwen4_moe` | SDPA with the indexer's top-k mask |
| LM head + loss (vocab 248,320) | `mosv/sft_qwen4.py` `CrossEntropy` | Liger fused linear-CE → Cut-Cross-Entropy → exact chunked fallback |
| MoSV experts (trainable) | `mosv/experts_qwen3.Steer` on each layer's MoE block | bf16 compute, fp32 master, `AdamW(fused=True)` |
| Layer choice | `mosv/self_settle.py` | discovery gates on all 40 layers + router audit + spaced top-K |

## Commands

```bash
bash colab/setup_g4.sh                                   # installs/validates the stack, prints versions
python colab/probe_g4.py --stage env,kernels             # NVFP4 kernel correctness + speed, fused CE (no download)
python colab/probe_g4.py --stage e2e                     # real model: load, sanity loss, fwd+bwd tok/s, top kernels

python -m mosv.self_settle --data train.jsonl --none-data general.jsonl --out /content/work/settled.json
python -m mosv.sft_qwen4 --data train.jsonl --eval-data eval.jsonl --out-dir /content/work/run1 \
    --layers-from /content/work/settled.json --sync-dir /content/drive/MyDrive/mosv/run1
```

Tests (CPU, no GPU needed): `pytest tests/test_nvfp4.py tests/test_qwen4_tiny.py` — a tiny random qwen4_moe model is
written in the RadixArk layout and the loader must reproduce its logits and MoSV gradients.


---

## Verified A100 / CUDA Qwen3-4B MoSV Stack (`mosv/sft_qwen3_cuda.py`)
Validated on Colab **A100-SXM4-80GB** (`SFT-v5`: `41.4 min`, `eval_loss 3.0999 → 2.6965 / ppl 14.83`, `8–11.2k seq tok/s`, `~8.1 CU`) and **A100-SXM4-40GB** (`SFT-v6` full-novel multi-turn up to `72,000` tokens/example, `31.8 / 39.5 GiB` VRAM, `~8.2 CU`):
1. **Liger-Kernel (`pip install liger-kernel`):** Patched *before* `AutoModelForCausalLM.from_pretrained` for fused Triton `LigerSwiGLUMLP`, `LigerRMSNorm`, `LigerRoPE`, and chunked `LigerFusedLinearCrossEntropyLoss` (`--ce-chunk 4096..8192` bounds LM-head VRAM `< 2 GiB` even at `100k` tokens).
2. **Pure C++ FlashAttention-2 (`attn_mask=None, is_causal=True, enable_gqa=True`)** with right-padding + `labels = -100` (`0 ms` mask overhead).
3. **Full-Book Multi-Turn Support + `--init-weights`:** Supports both single-turn `{"prompt", "reference"}` and full-novel multi-turn `{"messages": [...]}` (loss on all assistant turns in 1 continuous pass), plus adaptive 3-tier gradient checkpointing (`--no-ckpt-max`, `--half-ckpt-max`).
4. **Hard Runtime `8.0%` MLP Steering Envelope (`Steer.project_envelope_()`):** Tracks live detached `||Expert(x)|| / ||Base MLP(x)||` per layer (checkpoint-safe, zero extra forward passes) and projects `down` after every optimizer step so `gate * up * down` alignment cannot creep past the sweet spot.
5. **Sweet-Spot Export Lock (`8.0%` Flat Across All 6 Layers):** Systematic `0% → 10%` sweep showed `8.0%` flat beats Base by `+24.4` pts (`78.2` vs `53.8`), cuts AI slop `9 → 2`, boosts dialogue `2/7 → 5/7`, and preserves 100% multi-chapter memory (`Steer.calibrate_envelope(..., target_ratio=0.08)`).
