# Docs (Active Production Stack)

| Doc | Purpose |
|---|---|
| **[RECIPE_QWEN4_35B_ENV8.md](RECIPE_QWEN4_35B_ENV8.md)** | **Latest Qwen4-35B-A3B MoE recipe:** `MoSV-Qwen4-35B-A3B-Story-Env8-UD-Q4_K_M` (`6×256` GDN `[14,18,22,26,32,37]`, NVFP4 A100 training → `shexp 512→768` `Q8_0` GGUF export, pitfalls & tricks) |
| **[RECIPE_SFT_V5_ENV8.md](RECIPE_SFT_V5_ENV8.md)** | **Qwen3-4B production recipe:** `MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf` (`6×256` on `[14,17,21,29,32,34]`, flat `8.0%` runtime envelope, Colab A100 + LM Studio settings) |
| **[STEERING_ENVELOPE_LAW.md](STEERING_ENVELOPE_LAW.md)** | **Universal MoSV Steering Envelope Law:** why `||down||_F` caps alone fail, hard runtime `project_envelope_()` projection, and the `0% → 10%` sweep peaking at `8.0%` flat (`78.2` vs `53.8` Base) |
| **[SFT_EXPERTS_2REPLICA.md](SFT_EXPERTS_2REPLICA.md)** | **AMD ROCm Windows Stack:** Zero-offload 2-Replica long-horizon (`26,624`-token) MoSV Experts SFT (`mosv/sft_experts.py`, `TORCH_BLAS_PREFER_HIPBLASLT=1`) |
| **[../colab/README.md](../colab/README.md)** | **NVIDIA CUDA / Colab Stack:** A100 Liger-Kernel + FlashAttention-2 Qwen3-4B trainer (`mosv/sft_qwen3_cuda.py`) & Blackwell G4 NVFP4 Qwen4-35B-A3B trainer (`mosv/sft_qwen4.py`) |
| **[LOCKED_FIXES.md](LOCKED_FIXES.md)** | Mistakes made, what fixed each, and the regression guard that stops it from coming back |
| **[../paper/mosv.md](../paper/mosv.md)** | **Latest authoritative paper** (earlier drafts in `paper/archive/` are marked **REDACTED BY AUTHOR**) |
| **[../results/README.md](../results/README.md)** | Latest verified benchmark JSONs (`sft_v5/v6_envelope_sweep.json`, `qwen4_35b_settled.json`, `qwen4_35b_env8_sweep.json`, `qwen4_35b_v2_env8_sweep.json`) |
| **[../release/README.md](../release/README.md)** | Latest model card (`MoSV-Story-Writer-SFT-v5-Env8`) |

Earlier historical docs (`QUICKSTART.md`, `ROUTER_PIPELINE.md`, `V4_CREATIVE_PIPELINE.md`, `docs/history/`, etc.) are preserved in [`../archive/docs_legacy/`](../archive/docs_legacy/) (see [`../archive/ARCHIVE_MANIFEST.md`](../archive/ARCHIVE_MANIFEST.md)).
