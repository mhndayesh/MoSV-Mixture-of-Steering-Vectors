# Docs index: which version is which

Updated 2026-12-01. Start with `../READ_FIRST.md` (where we stopped). Old and failed work is in `../archive/`
(reasons in `../archive/FAILED_IDEAS.md`, every move in `../archive/MANIFEST.tsv`).

Code: `main` keeps only the v6.0.1 method and what it imports (cleaned 2026-12-01). The code of v1-v5 and the RL
trainers is at git tag `pre-cleanup-2026-12-01`; the gate, answer-writing and one-model code is last at `8de5985`.
The docs below still describe them.

## Versions

| Version | Model | What it was | Status | Doc |
|---|---|---|---|---|
| v1-v3 | Qwen3-4B | steering vectors trained by RL, router picks one | historical (v3 kept as an earlier model) | `PROGRESS.md`, `../archive/FAILED_IDEAS.md` |
| v4 | Qwen3-4B | vectors distilled into a real MoE layer that stock llama.cpp runs | **released earlier model** (still in README) | `V4_MOE.md` |
| v5 | Bonsai-4B 1-bit | RL straight into the GGUF with llama.cpp sampling | done, research | `V5_BONSAI.md` |
| v6.0 | Gemma 4 12B | v5's RL moved to Gemma | **failed**: no gain (no headroom, judge was noise) | `V6_GEMMA.md` sections 1-5 |
| **v6.0.1** | Gemma 4 12B | headroom gate + yes/no checks + tell-check-train | **SHIPPED, the main released model** (HF `mhndayesh/MoSV-Gemma-4-12B-v6.0.1`) | `V6_GEMMA.md` sections 6-8 |
| **v6.0.1 on Qwen3-4B** | Qwen3-4B | the v6.0.1 method, debugging + system_design, one reusable router | **RELEASED 2026-12-01** (HF `mhndayesh/MoSV-Qwen3-4B-v6.0.1`), test: debugging 0.11 -> 0.63, system_design 0.41 -> 0.68 | `bible/qwen4b.md` |
| **MoSV-Qwen3-4B-Coder** | Qwen3-4B | router pipeline (none, debugging, performance, security) + direct training | **RELEASED 2026-12-02** (HF `mhndayesh/MoSV-Qwen3-4B-Coder`) | `ROUTER_PIPELINE.md`, `../release/MoSV-Qwen3-4B-Coder/README.md` |
| v7-v10 | Gemma 4 12B / Qwen3-4B | LoRA-like supervised (v7), fast RL (v8), story RL (v9), v6.0.1 on Qwen (v10), INT4 engine | **RETRACTED 2026-11-30** by the owner: **DELETED 2026-12-01**: code, commits, results and models removed for good | `../READ_FIRST.md` |

**Default training method (owner, 2026-12-01):** `python -m v6_0_1.train --run NAME [--data FILE]`, like a LoRA. See
`../READ_FIRST.md`. The other training methods in these docs were tested and are not the default.

## Other docs

| Doc | What |
|---|---|
| `REFERENCE.md` | the reusable recipe, data formats and rules |
| `TRAINING_BIBLE.md` | training rules distilled from v3-v6.0.1 |
| `PROGRESS.md` | the running log of the project |
| `reddit/` | the public post and its charts |
