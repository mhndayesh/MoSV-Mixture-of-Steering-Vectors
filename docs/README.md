# Docs

| Doc | For |
|---|---|
| **[QUICKSTART.md](QUICKSTART.md)** | make your own MoSV model |
| **[ROUTER_PIPELINE.md](ROUTER_PIPELINE.md)** | train a router on a lot of grouped data (worked example: MoSV-Qwen3-4B-Coder) |
| **[../paper/mosv.md](../paper/mosv.md)** | the paper: the method end to end, results and limits |
| [REFERENCE.md](REFERENCE.md) | data formats, rules for prompts and answers, what to check |
| [TRAINING_BIBLE.md](TRAINING_BIBLE.md) | training lessons from v3 to v6.0.1 |
| [bible/qwen4b.md](bible/qwen4b.md), [V6_GEMMA.md](V6_GEMMA.md) sections 6-8 | every choice of the v6.0.1 models |

Everything below is **history**: how the method got here. It names code that is no longer on `main`; find it at the git tag
`pre-cleanup-2026-12-01` or commit `8de5985`.

## Versions

| Version | Model | What it was | Status | Doc |
|---|---|---|---|---|
| v1-v3 | Qwen3-4B | steering vectors trained by RL, router picks one | historical (v3 kept as an earlier model) | `PROGRESS.md` |
| v4 | Qwen3-4B | vectors distilled into a real MoE layer that stock llama.cpp runs | **released earlier model** (still in README) | `V4_MOE.md` |
| v5 | Bonsai-4B 1-bit | RL straight into the GGUF with llama.cpp sampling | done, research | `V5_BONSAI.md` |
| v6.0 | Gemma 4 12B | v5's RL moved to Gemma | **failed**: no gain (no headroom, judge was noise) | `V6_GEMMA.md` sections 1-5 |
| **v6.0.1** | Gemma 4 12B | headroom gate + yes/no checks + tell-check-train | **SHIPPED, the main released model** (HF `mhndayesh/MoSV-Gemma-4-12B-v6.0.1`) | `V6_GEMMA.md` sections 6-8 |
| **v6.0.1 on Qwen3-4B** | Qwen3-4B | the v6.0.1 method, debugging + system_design, one reusable router | **RELEASED 2026-12-01** (HF `mhndayesh/MoSV-Qwen3-4B-v6.0.1`), test: debugging 0.11 -> 0.63, system_design 0.41 -> 0.68 | `bible/qwen4b.md` |
| **MoSV-Qwen3-4B-Coder** | Qwen3-4B | router pipeline (none, debugging, performance, security) + direct training | **RELEASED 2026-12-02** (HF `mhndayesh/MoSV-Qwen3-4B-Coder`) | `ROUTER_PIPELINE.md`, `../release/MoSV-Qwen3-4B-Coder/README.md` |
| v7-v10 | Gemma 4 12B / Qwen3-4B | LoRA-like supervised (v7), fast RL (v8), story RL (v9), v6.0.1 on Qwen (v10), INT4 engine | **RETRACTED 2026-11-30** by the owner: **DELETED 2026-12-01**: code, commits, results and models removed for good | not kept |

| Doc | What |
|---|---|
| `PROGRESS.md` | the running log of the project |
| `SYSTEM_DESIGN_BRANCHES.md` | six topics that overlapped too much |
| `../paper/` | the papers: v3, v4, v6.0.1 |
| `reddit/` | the public post and its charts |
