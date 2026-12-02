# Docs

## Start here

| Doc | For |
|---|---|
| **[QUICKSTART.md](QUICKSTART.md)** | make your own MoSV model: 11 steps, from the setup to the gate, the training, the router tune and the test, with a small example to run first |
| **[ROUTER_PIPELINE.md](ROUTER_PIPELINE.md)** | train a router on a lot of labeled data (worked example: MoSV-Qwen3-4B-Coder); the order to use now; the router tune and what it measured |
| [LOCKED_FIXES.md](LOCKED_FIXES.md) | mistakes made, what fixed each, and the test or guard that stops it from coming back |
| [../paper/mosv.md](../paper/mosv.md) | the paper, **a draft**: the method end to end, results and limits |
| [../results/README.md](../results/README.md) | the measured numbers, one file per run or test, and which doc cites each |
| [../release/README.md](../release/README.md) | the model cards: results, limits and how to run each released model |

History: [history/](history/README.md). How the earlier models were made, true when written. Those pages name code
that is no longer on `main`.

## Versions

The newest released model is MoSV-Qwen3-4B-Coder (2026-12-02). New Gemma 4 12B and Qwen3-4B models with the current
method are in training.

| Version | Base model | What it was | Status | Doc |
|---|---|---|---|---|
| v1-v3 | Qwen3-4B | one fixed steering vector per topic, trained by RL; a router picks one per prompt | history; the v3 vectors are on Hugging Face at `mhndayesh/mosv` | [history/PROGRESS.md](history/PROGRESS.md) |
| v4 | Qwen3-4B | the v3 vectors distilled into expert layers inside one GGUF, picked per token | released earlier, on Hugging Face at `mhndayesh/mosv` | [history/V4_MOE.md](history/V4_MOE.md) |
| v5 | Bonsai-4B (1-bit) | RL straight into the GGUF experts, one engineering expert | research, finished 2026-11-26 | [history/V5_BONSAI.md](history/V5_BONSAI.md) |
| v6.0 | Gemma 4 12B | v5's RL moved to Gemma | failed: no gain | [history/V6_GEMMA.md](history/V6_GEMMA.md) sections 1-5 |
| v6.0.1 | Gemma 4 12B | headroom gate, yes/no checks, supervised "tell, check, train" | released 2026-11-27: `mhndayesh/MoSV-Gemma-4-12B-v6.0.1` | [history/V6_GEMMA.md](history/V6_GEMMA.md) sections 6-8 |
| v6.0.1 on Qwen3-4B | Qwen3-4B | the v6.0.1 method with debugging and system-design experts | released 2026-12-01: `mhndayesh/MoSV-Qwen3-4B-v6.0.1` | [history/QWEN3_4B_V6_0_1.md](history/QWEN3_4B_V6_0_1.md) |
| MoSV-Qwen3-4B-Coder | Qwen3-4B | the first run of the router pipeline (none, debugging, performance, security) and training on finished answers | released 2026-12-02: `mhndayesh/MoSV-Qwen3-4B-Coder` | [ROUTER_PIPELINE.md](ROUTER_PIPELINE.md), [card](../release/MoSV-Qwen3-4B-Coder/README.md) |
| current method | Gemma 4 12B, Qwen3-4B | router from the pipeline, fitted with the run's own answers; a router tune after the experts; second version of the group rules; Gemma trained on its own 4-bit GGUF. The gate before the answers was built later and not run for these two models (`../TICKETS.md` T-006) | in training, no result yet | [QUICKSTART.md](QUICKSTART.md), `../TICKETS.md` T-005 |

Numbers of the three released models: [../README.md](../README.md#results-so-far).
