# Steering Lab

CPU-only experimentation ground for activation steering, alongside the MoSV repo
(`../MoSV-Mixture-of-Steering-Vectors`). **Hard constraint: no GPU use** — the GPUs power
Hermes inference (LM Studio ROCm). Everything here runs on CPU with small models from the
local HF cache.

## Environment

- `.venv` — Python 3.12 (uv), CPU torch + transformers + numpy + deepsteer
- Local models (HF cache, no downloads needed):
  - `Qwen/Qwen3-0.6B` — fastest, default for experiments
  - `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`, `Qwen--Qwen3-4B-Base` (also at `C:\llm\models\qwen3-4b-base\hf`)
  - `google/gemma-4-12B-it` — too big for comfortable CPU work; avoid

## Experiments

| File | What it does | Status |
|---|---|---|
| `exp1_contrastive_steering.py` | RepE core loop on Qwen3-0.6B: contrastive mean-difference vectors (story-style vs neutral) at layers 8/12/16/20/24, alpha sweep {0,2,4,8} at layer 16, story-vocabulary-rate metric + samples → `results/exp1_*.json` | running |

## Planned (CPU-feasible)

- **exp2** — layer sweep: which layer steers a style concept best (tests the EMNLP-2025
  steerability-emergence claim on a tiny model)
- **exp3** — multi-vector composition: add story + formal-tone vectors together, check both
  behaviors appear (prep for MoSV E5 vector library)
- **exp4** — deepsteer geometry: cosine matrix between topic directions, do they collide?
- **exp5** — YaPO-style: learn a steering vector from preference pairs on CPU (0.6B, small
  batch) instead of mean-difference

## Resources found (2026-12-12 research pass)

- Mancelle (steerable-by-design): code `github.com/d0rbu/mancelle`, model HF `d0rb/Mancelle-3B`,
  pretraining feature data HF `buckets/henryac/nano-gpt-pretrain-steer`, SFT data + evals in
  GitHub releases. Built on nanochat/modded-nanogpt lineage.
- YaPO: `github.com/MBZUAI-Paris/YaPO` — `src/data_prep/generate_rejected.py` (on-policy
  rejected answers → DPO pairs), `train.sh --mode sparse|dense`, AMD install script present.
- deepsteer: `pip install deepsteer` — `deepsteer.steering` (training-time steering, LoRA
  trainers, curriculum), `deepsteer.directions` (mean-diff, LEACE, probe-weight),
  `deepsteer.causal` (ablation/steering sweeps). Apache-2.0, 6 companion papers.
- EPFL persona-vector pretraining: `github.com/epfl-dlab/pretraining_persona` (extraction,
  checkpoint sweeps, preventative steering + data filtering experiments).