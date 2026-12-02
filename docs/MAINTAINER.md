# Maintainer notes

Notes for the person maintaining this repo. New here? Read [README.md](README.md) and [docs/QUICKSTART.md](docs/QUICKSTART.md).

Last updated: 2026-12-01. Version map: `docs/README.md`.

## Current version: v6.0.1 (shipped)

| | |
|---|---|
| **Main released model** | **v6.0.1**, Gemma 4 12B, HF `mhndayesh/MoSV-Gemma-4-12B-v6.0.1` (teaching, debugging, story experts) |
| **Method** | Headroom gate, yes/no behavior checks (Claude Haiku), supervised "tell, check, train". Doc: `docs/V6_GEMMA.md` sections 6-8, paper `paper/archive/paper_v6_0_1.md` |
| **Locked test** | Trained better than base on 81% (debugging) / 98% (teaching) / 62% (story) of prompts; debugging behavior 0.174 -> 0.442 |
| **Code** | `mosv/` (one package since 2026-12-02; before that `v6_0_1/`, `v5/`, `v6/`, `moe/`) |

## Training method: the default (owner, 2026-12-01)

**Train the experts directly on a file of finished answers, like a LoRA.** One command, one copy of the model, one
card, no answer writing, no judge:

```powershell
$env:MOSV_MODEL = "qwen4b"                                   # omit for Gemma 4 12B
python -m mosv.train --run NAME                            # the model's saved data
python -m mosv.train --run NAME --data my_data.jsonl       # any data: {"topic", "prompt", "answer"} per line
python -m mosv.train --run NAME --data my_data.jsonl --cards 2   # only for a model too big for one card
```

- Proof (Qwen3-4B, 2026-12-01): on the released model's 387 saved answers, 13.2 min, and all 5,898,240 expert numbers
  came out identical to the released ones (0 different). A new topic in a custom file also trains (router refits).
- The experts learn what the answers contain: filter the data first. The saved 387 answers are the model's own (written
  under the topic's rules, checked by Haiku). **Downloaded answers are not tested yet with this model.**
- Many experts in one run: tested with 8 (debugging + 7 system-design, 282 answers, 2026-12-01): 10.4 GB peak, every
  held-out topic's loss fell, exported and answered in llama.cpp. Needs 20+ answers per topic.
- **Step 1 of every run is the router** (owner, 2026-12-02): fitted on the run's own data, whole answers, checked on
  held-out prompts; then the experts train. `--reuse-router` takes the saved router instead (repeats a released run).
  Measured on unseen prompts (small test): none 99 %, debugging 94-99 %, but the six branches only 21-75 % of tokens.
- **Newest release: MoSV-Qwen3-4B-Coder (2026-12-02)**, run `checkpoints/qwen4b/experts3` step 50, router `router_v1`, GGUF
  `experts3.gguf` (sha256 801034c6...). No locked test; performance is the weak expert.
- **Router data pipeline (locked 2026-12-02):** `docs/ROUTER_PIPELINE.md`; classes none, debugging, performance, security.
- `--cards 2` (`mosv/two_cards.py`): whole layers on each card, hand-offs through the CPU, native Windows only, never
  tensor parallel. Test: 3 steps, losses 1.1082 / 1.1088 / 0.9521, the same as one card; 6.9 + 4.0 GB. It is for fit, not speed.
- **Archived 2026-12-01 (owner), out of git:** the RL trainers (v5, v6.0), the gate and answer-writing pipeline
  (`gate.py`, `build_data.py`), the one-model writer (`one_model/`) and the v5/v6 prompt builders. Local copy:
  `archive/old_training_2026-12-01/`; last in git at `8de5985` (`git checkout 8de5985 -- <path>`).
- Testing a checkpoint stays: `evaluate.py` with `checks.py` and `answers.py`.

## The recipe behind the released models (owner, 2026-11-30): v5 -> v6 -> v6.0.1

History: how the released models' data was made. The gate and tell-check-keep code is archived (see above).

"Version 5, version 6, version 6.0.1 was the best. Version 6.0.1 was the peak of the project, the final polished
version." What the released models were made with:

| From | What the recipe takes | Doc |
|---|---|---|
| v5 | Experts written straight into the GGUF; llama.cpp writes the answers (stock runtime, both cards) | `docs/V5_BONSAI.md` |
| v6 | Gated experts on a few layers, one expert per topic, base model frozen (`mosv/experts_gemma4.py`) | `docs/V6_GEMMA.md` sections 1-5 |
| **v6.0.1** | **The method:** headroom gate first; yes/no behavior checks (Haiku, one answer per call, repeat >= 85%); **tell, check, train** (told answers, keep only those that pass and beat the plain answer, supervised training on the plain prompt); pick on dev, locked test once | `docs/V6_GEMMA.md` sections 6-8, `paper/archive/paper_v6_0_1.md` |

Not part of the recipe: the RL training of v5 and v6.0 (v6.0 gave no gain; v6.0.1 replaced it with supervised
training).

## Per-model design bibles (the v6.0.1 method, locked per base model)

| Model | Bible | Topics | Locked test |
|---|---|---|---|
| Gemma 4 12B (shipped v6.0.1) | `docs/V6_GEMMA.md` sections 6-8 | teaching, debugging, story | debugging 0.174 -> 0.442 (81 % better) |
| **Qwen3-4B** (released 2026-12-01, HF `mhndayesh/MoSV-Qwen3-4B-v6.0.1`) | **`docs/bible/qwen4b.md`** (`MOSV_MODEL=qwen4b`) | debugging, system_design | debugging 0.11 -> 0.63 (98 % better), system_design 0.41 -> 0.68 (79 %) |

## Repo cleaned on 2026-12-01 (owner)

`main` keeps only direct training and testing, now all in `mosv/` (2026-12-02),
plus the data-picking and report scripts. Removed: v3, v4 training, the RL trainers, old reports
and tests (57 files). All of it is at git tag **`pre-cleanup-2026-12-01`**:
`git checkout pre-cleanup-2026-12-01 -- <path>` brings a file back.

## Retracted on 2026-11-30 (owner): everything after v6.0.1

The owner's verdict: the work after v6.0.1 was not sound. **v7, v8, v9 and v10 are retracted** from this branch:
their code, docs, tests and results are removed, and `v5/`, `v6/`, `mosv/` went back to the `v6.0.1` tag. Since
then (2026-11-30, owner-approved) they carry only: the model switch (`mosv/model.py`, Qwen3-4B), the system_design
topic, the reusable router, the free-slot writer fix and GPU sampling for Qwen (see `docs/bible/qwen4b.md`).
**Deleted 2026-12-01 (owner):** the branch, its commits, results and model files (82 GB) are gone; nothing of v7-v10 is kept.
Kept from after the tag, because they are about v6.0.1 itself: the license, the speed and answer-length test
(`reports/speed_v6_0_1.py`, `results/speed_v6_0_1/`), the Reddit post and the README.

## Not committed

Commit rule: no Claude co-author or session trailers in this repo. Push only when the owner asks.

## Things that bite

- Never copy **straight** between the two cards (54 of 1,600 copies wrong). Through the CPU is fine: `mosv/two_cards.py`.
- Both cards at once: native Windows only. From WSL it froze the PC.
- Card numbers: Windows HIP 0 = M.2 card, HIP 1 = main card; Vulkan0 = main, Vulkan1 = M.2; WSL dev 0 = M.2.
- LM Studio stays on port 1234, the local llama server on 8081: never stop them.
- Recommended sampling with every sampler written out (temperature 1.0, top_k 64, top_p 0.95, rest off).
