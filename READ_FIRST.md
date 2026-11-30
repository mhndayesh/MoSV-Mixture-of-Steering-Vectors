# READ FIRST, before touching anything (llm_steering_rl)

Last updated: 2026-11-30. Version map: `docs/README.md`.

## Current version: v6.0.1 (shipped)

| | |
|---|---|
| **Main released model** | **v6.0.1**, Gemma 4 12B, HF `mhndayesh/MoSV-Gemma-4-12B-v6.0.1` (teaching, debugging, story experts) |
| **Method** | Headroom gate, yes/no behavior checks (Claude Haiku), supervised "tell, check, train". Doc: `docs/V6_GEMMA.md` sections 6-8, paper `paper/paper_v6_0_1.md` |
| **Locked test** | Trained better than base on 81% (debugging) / 98% (teaching) / 62% (story) of prompts; debugging behavior 0.174 -> 0.442 |
| **Code** | `v6_0_1/` (as tagged `v6.0.1`), with `v6/`, `v5/`, `moe/`, `rl/` |

## The recipe (owner, 2026-11-30): v5 -> v6 -> v6.0.1

"Version 5, version 6, version 6.0.1 was the best. Version 6.0.1 was the peak of the project, the final polished
version." This line is the recipe all new work uses:

| From | What the recipe takes | Doc |
|---|---|---|
| v5 | Experts written straight into the GGUF; llama.cpp writes the answers (stock runtime, both cards) | `docs/V5_BONSAI.md` |
| v6 | Gated experts on a few layers, one expert per topic, base model frozen (`v6/steer.py`) | `docs/V6_GEMMA.md` sections 1-5 |
| **v6.0.1** | **The method:** headroom gate first; yes/no behavior checks (Haiku, one answer per call, repeat >= 85%); **tell, check, train** (told answers, keep only those that pass and beat the plain answer, supervised training on the plain prompt); pick on dev, locked test once | `docs/V6_GEMMA.md` sections 6-8, `paper/paper_v6_0_1.md` |

Not part of the recipe: the RL training of v5 and v6.0 (v6.0 gave no gain; v6.0.1 replaced it with supervised
training).

## Per-model design bibles (the v6.0.1 method, locked per base model)

| Model | Bible | Topics | Locked test |
|---|---|---|---|
| Gemma 4 12B (shipped v6.0.1) | `docs/V6_GEMMA.md` sections 6-8 | teaching, debugging, story | debugging 0.174 -> 0.442 (81 % better) |
| **Qwen3-4B** (released 2026-12-01, HF `mhndayesh/MoSV-Qwen3-4B-v6.0.1`) | **`docs/bible/qwen4b.md`** (`MOSV_MODEL=qwen4b`) | debugging, system_design | debugging 0.11 -> 0.63 (98 % better), system_design 0.41 -> 0.68 (79 %) |

## Repo cleaned on 2026-12-01 (owner)

`main` keeps only the v6.0.1 method (`v6_0_1/`) and what it imports (`v5/`, `v6/`, `moe/` GGUF writing,
`rl/api_judge.py`), plus the data-picking and report scripts. Removed: v3, v4 training, the RL trainers, old reports
and tests (57 files). All of it is at git tag **`pre-cleanup-2026-12-01`**:
`git checkout pre-cleanup-2026-12-01 -- <path>` brings a file back.

## Retracted on 2026-11-30 (owner): everything after v6.0.1

The owner's verdict: the work after v6.0.1 was not sound. **v7, v8, v9 and v10 are retracted** from this branch:
their code, docs, tests and results are removed, and `v5/`, `v6/`, `v6_0_1/` went back to the `v6.0.1` tag. Since
then (2026-11-30, owner-approved) they carry only: the model switch (`v6_0_1/model.py`, Qwen3-4B), the system_design
topic, the reusable router, the free-slot writer fix and GPU sampling for Qwen (see `docs/bible/qwen4b.md`).
**Deleted 2026-12-01 (owner):** the branch, its commits, results and model files (82 GB) are gone; nothing of v7-v10 is kept.
Kept from after the tag, because they are about v6.0.1 itself: the license, the speed and answer-length test
(`reports/speed_v6_0_1.py`, `results/speed_v6_0_1/`), the Reddit post and the README.

## Not committed

Commit rule: no Claude co-author or session trailers in this repo. Push only when the owner asks.

## Things that bite

- Never pass data between the two cards (a bf16 run split across them returned garbage; PCIe errors on the M.2 slot).
- Card numbers: Windows HIP 0 = M.2 card, HIP 1 = main card; Vulkan0 = main, Vulkan1 = M.2; WSL dev 0 = M.2.
- LM Studio stays on port 1234, the local llama server on 8081: never stop them.
- Recommended sampling with every sampler written out (temperature 1.0, top_k 64, top_p 0.95, rest off).
