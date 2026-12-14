#!/usr/bin/env bash
# Colab G4 (NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, sm_120) environment for MoSV on Qwen4-35B-A3B NVFP4.
# Idempotent; prints what it found. Run from the repo root:  bash colab/setup_g4.sh
set -uo pipefail

echo "== GPU / driver"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader || true

echo "== torch (keep Colab's build if it already ships sm_120 kernels, else install the CUDA 13.0 wheel)"
if python -c "import torch,sys; sys.exit(0 if 'sm_120' in torch.cuda.get_arch_list() else 1)" 2>/dev/null; then
  echo "torch has sm_120: keeping it"
else
  pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu130
fi

echo "== core (transformers >= 5.27 has qwen4_moe)"
export HF_XET_HIGH_PERFORMANCE=1
pip install -q -U "transformers>=5.27" accelerate safetensors "huggingface_hub>=1.0"

echo "== kernels (prebuilt wheels / pure-Triton packages only; skip anything that hangs compiling from source)"
timeout 120 pip install -q -U flash-linear-attention || echo "fla: install failed (GDN falls back to torch: slow)"
timeout 120 pip install -q -U liger-kernel || echo "liger: install failed (CE falls back to chunked)"
timeout 120 pip install -q -U kernels || echo "kernels (HF hub kernels for causal-conv1d): install failed"
timeout 120 pip install -q -U --only-binary=:all: cut-cross-entropy || echo "cce: no wheel (using liger/chunked)"

python - <<'EOF'
import importlib, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch", torch.cuda.get_arch_list())
print("device", torch.cuda.get_device_name(0), "cc", torch.cuda.get_device_capability(0))
for m in ("triton", "transformers", "fla", "liger_kernel", "cut_cross_entropy", "kernels", "causal_conv1d"):
    try:
        mod = importlib.import_module(m); print(f"  {m:18s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {m:18s} MISSING ({type(e).__name__})")
EOF
