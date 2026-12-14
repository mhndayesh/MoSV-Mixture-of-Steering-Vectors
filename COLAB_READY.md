# MoSV — Google Colab Fork (colab branch)

Branched cleanly from `v2` commit `88eff75` for independent Google Colab GPU/TPU sessions.

- **Colab CLI ready:** `google-colab-cli 0.8.1` is already installed globally on this PC and signed in as `mhnd123@gmail.com` (`colab usage` / `colab new --gpu A100` / `colab upload` / `colab exec` / `colab download` / `colab stop`).
- **Latest MoSV code included:** `mosv/sft_experts.py` (`--layers`, `TORCH_BLAS_PREFER_HIPBLASLT=1`, speed squeezes), `mosv/router_story_2cat.py` (auto-reads `ckpt["layers"]`), `mosv/gguf_qwen3.py`, and `steering_lab/` (CLPS + Self-Placing + 72-run scaling scripts).
- **Active local training note:** The main repo `MoSV-Mixture-of-Steering-Vectors` is untouched; keep Colab experiments isolated in this directory.
