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

## Next-Run CUDA Speedup Checklist (A100 / G4 Qwen3-4B & Multi-Expert Runs)
Learned from our `SFT-v5` A100-80GB run (`~6,000–7,400 tgt tok/s` with full `151,936`-vocab KL):
1. **Liger-Kernel (`pip install liger-kernel`):** Drop-in Triton fusion for Qwen3 RoPE, RMSNorm, SwiGLU, and `FusedLinearCrossEntropy` (zero compile warmup; removes ~540 eager kernel launches/micro-batch).
2. **`torch.compile(dynamic=True)` with power-of-2 bucket padding (`512, 1024, 2048, 4096, 8192`):** Eliminates shape-recompilation stalls while adding ~1.3–1.5× throughput on long multi-expert runs.
3. **Hidden-State Anchor (`||h_steered - h_base||²`) instead of full `151,936`-vocab KL:** Saves the entire second `151k`-vocab LM-head matmul + `fp32` `log_softmax` pass (~40% of step time) while keeping Base Instruct's hidden representation anchored.
4. **Always use pure FlashAttention-2 (`attn_mask=None, is_causal=True, enable_gqa=True`) with right-padding + `labels=-100`:** Never pass a 4D float attention mask to SDPA (which silently disables FlashAttention).
5. **Universal `10–15%` MLP Steering Envelope (`DOWN_SCALE = 0.06`):** Required for all future experts (story, code, math, etc.) to preserve Base instruction identity and prevent multi-turn copy loops.
