# Results

The measured numbers behind the model cards, the docs and the papers. One file per run or per test.

**What is in git and what is not.** The prompts and answers of the datasets are not in git: the datasets are
research-only and the test prompts stay locked. These files hold numbers, prompt ids and hashes. The only full texts
are demo prompts written for a demo or a speed test and the models' answers to them (`v6_0_1_demo.md`,
`speed_v6_0_1/outputs.md`, `speed_v6_0_1/speed.json`, `v5_run_log.txt`, and the text fragments in `v4_switches.txt`).

**One field to read with care.** The `v6_0_1_eval_*` and `qwen4b_eval_*` files have a field `trained_wins_pct`, and
`v5_engineering_test_scores.json` has `second_beats_first_pct`. Both count a tie as half a win, so they are not "the
share of prompts that got better". The docs and cards give exact counts instead (better / worse / same), recomputed
from the per-prompt check files, which are not in git.

The `gguf` field in some older files is a path on the machine that ran the test. In the two files of the current
models it is the tested file's name, size and sha256. The name is the one the file had when it was tested. The two
final files (`test_after_router_tune.gguf`) are published under new names, same bytes and same sha256:
`MoSV-Qwen3-4B-Q8_0.gguf` (tested as `all7d_steer_tuned.gguf`) and `MoSV-Gemma-4-12B-QAT-Q4_0.gguf` (tested as
`g_all7b_steer_tuned.gguf`).

## Latest Verified Milestone: `MoSV-Story-Writer-SFT-v5-Env8` (2026-12-14)

| File | Model | What it holds | Cited by |
|---|---|---|---|
| `sft_v5_envelope_sweep.json` | `MoSV-Story-Writer-SFT-v5-Env8` (`Qwen3-4B-Instruct-2507`, `6×256` on `[14,17,21,29,32,34]`) | Exact `0% → 10%` flat runtime `\|\|Expert\|\| / \|\|Base MLP\|\|` sweep on 3 prompts / 7 turns (`0–100` objective rubric): peaks at **`8.0%` flat (`78.2` vs `53.8` Base, `9 → 2` slop, `2/7 → 5/7` dialogue, `c4=0.016, r4=0.005`)** | `README.md`, `paper/mosv.md`, `docs/RECIPE_SFT_V5_ENV8.md`, `docs/STEERING_ENVELOPE_LAW.md`, `release/MoSV-Qwen3-4B-Writing/README.md` |
| `sft_v6_envelope_sweep.json` | `SFT-v6` Full-Novel Multi-Turn (`Qwen3-4B-Instruct-2507`, 58 train / 4 eval complete novels up to `72k` tokens) | Exact `1% → 10%` flat runtime envelope sweep on the same 3-prompt / 7-turn rubric: peaks at **`8.0%` flat (`74.3`, `3` slop, `6/7` dialogue)** | `README.md`, `paper/mosv.md`, `docs/STEERING_ENVELOPE_LAW.md` |

## Current models

Trained and tested 2026-12-02 with the current method, seven topics each, the same 286 test prompts. Published
2026-12-02 on Hugging Face: [mhndayesh/MoSV-Qwen3-4B](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B) and
[mhndayesh/MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B).

| File | Model | Cited by |
|---|---|---|
| `mosv_qwen3_4b.json` | MoSV-Qwen3-4B (7 topics), run `all7d` | `paper/mosv.md` (every number and chart of this model); `README.md` "Results so far"; the card `release/MoSV-Qwen3-4B/README.md`; `docs/ROUTER_PIPELINE.md` (the router tune); `docs/LOCKED_FIXES.md` F-10; `TICKETS.md` T-002 |
| `mosv_gemma4_12b.json` | MoSV-Gemma-4-12B (7 topics), run `g_all7b` | `paper/mosv.md` (every number and chart of this model); `README.md` "Results so far"; the card `release/MoSV-Gemma-4-12B/README.md`; `docs/LOCKED_FIXES.md` F-7 and F-10; `TICKETS.md` T-002 |

![Habit score per topic, base model and model with MoSV experts](../paper/figures/f1_habits.png)

*Habits: the share of the topic's four habit checks passed, base model and the same model with MoSV experts. Keys:
`test_after_router_tune.topics.<topic>.behavior_base`, `behavior_mosv`.*

![Better, worse, same per topic](../paper/figures/f2_better_worse_same.png)

*Better / worse / same: the test prompts where the model's answer passes more, fewer or as many habit checks as the
base answer to the same prompt. Keys: `test_after_router_tune.topics.<topic>.better`, `worse`, `same`.*

![Guard passes per topic, base model and model with MoSV experts](../paper/figures/f3_guard.png)

*Guard: the share of answers that pass the topic's guard question, with the counts beside each row. Keys:
`test_after_router_tune.topics.<topic>.guard_base`, `guard_mosv`.*

`python paper/make_figures.py` makes these three charts, and the other charts of [the paper](../paper/mosv.md), from
the two result files and from nothing else.

**How they were made.** `python -m mosv.summary` wrote each file from the run's log and the two reports of
`mosv.compare` (`docs/QUICKSTART.md`, step 11). Numbers only: no prompt and no answer.

**Their `source` paths are not in git.** `checkpoints/...` (the run's log) and `data_review/...` (the compare reports)
are private folders on the machine that trained the models. The paths say where each number came from; a reader of
the repo cannot open them.

Both files have the same top-level keys:

| Key | What it holds |
|---|---|
| `model` | the model's name in the code: `qwen4b` or `gemma12b` |
| `run` | the name of the training run |
| `source` | the run's log file (not in git) |
| `classes` | the router's 8 classes: `none` and the seven topics |
| `layers` | the three expert layers |
| `training_answers` | kept training answers per topic |
| `trained`, `held_out` | how many of those answers were trained on, and how many were held out to measure the loss |
| `router` | the router as first fitted, experts off: `texts` (fitted and held out), `sampled_tokens`, and `held_out_accuracy` per layer, for prompt and answer tokens, per class. In the Qwen file `texts` is empty (`null`) on purpose: that router was fitted in an earlier run, the fit was finished from its pieces on disk, and its log holds no text count. The first of the file's `notes` gives the counts (79,043 fitted, 8,980 held out) |
| `experts` | the experts' run: `steps`, `best_step`, the held-out loss of the plain model, of the plain model told the rules, and of the model at the best step (overall and per topic), `gap_closed`, the median seconds per step, the peak card memory in GB |
| `test` | the test of the best checkpoint **before the router tune**: the tested GGUF (`file`, `bytes`, `sha256`), totals, and per topic the prompts, habit score (`behavior_*`), guard share, better / worse / same, mean tokens, unfinished answers (`cut_off_*`) and the pass share of each check (`checks`: `b1`-`b4` are the habits, `g1` the guard) |
| `router_tune` | the tune: the checkpoint it started from, `texts`, per tuned layer whether the new router was `fitted` (taken) or the `earlier` one kept, accuracy `before` and `after` with the experts on, `layers_agree`, `layers_agree_and_right`, and `seconds` |
| `test_after_router_tune` | the same test on the tuned checkpoint: **each model's final test** |
| `notes` | a list of sentences on what the numbers alone do not show: the router was fitted in an earlier run and reused; the 286 test prompts were used on earlier runs, with those runs' results; the name the tested file is published under. The Gemma file also says where its training answers come from |

Read them with the limits in `README.md` ("Read this with care") and on the two cards. The totals `guard_passed_*`
are each topic's guard share times its prompts, rounded, then added.

## MoSV-Qwen3-4B-Creative-v4-4Cat-Top2 (2026-12-09, 4-category token-span Soft Top-2 on-policy GRPO)

| File | Model | What it holds | Cited by |
|---|---|---|---|
| `creative_v4_4cat_top2_qwen3_4b.json` | `MoSV-Qwen3-4B-Creative-v4-4Cat-Top2` (`Qwen3-4B-Instruct-2507`; `none`, `dialogue`, `first_person`, `third_person_narrative`) | Shipped GGUF size and `sha256`; 1:1 domain-symmetric 4-category token-span router accuracy on unseen held-out texts and live chat-templated EQ-Bench v3 (`F-15`); Soft Top-2 (`SOFTMAX`, `expert_used_count=2`) + Phase A jitter + 2-GPU zero-spill GRPO metrics (`F-16`); 3-seed × 3-pass (`576` total paired evals) EQ-Bench Creative Writing v3 scores (`39.05` vs `36.52` Base, `+2.54`, 95% CI `[+0.69, +4.33]`, `23W / 9L`, `96/96` clean stops) | `docs/V4_CREATIVE_PIPELINE.md`; `docs/V2_RL_STRATEGY.md`; `docs/V2_NOTES.md`; `docs/LOCKED_FIXES.md` `F-15` and `F-16`; `docs/README.md`; `TICKETS.md` `T-008` |

## MoSV-Qwen3-4B-Writing (released 2026-12-06, 44.7k creative-writing scale run)

| File | Model | What it holds | Cited by |
|---|---|---|---|
| `writing_qwen3_4b.json` | [MoSV-Qwen3-4B-Writing](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Writing) (`Qwen3-4B`; `character`, `children`, `poetry`, `scifi`, `screenplay`, `story`, `worldbuilding` + `none`) | Shipped GGUF size and `sha256`; 44,718-pair joint expert training loss and norm bounds (`F-13`); sequential in-RAM 8-class router accuracy and layer agreement (`F-14`); 27-prompt uncapped diagnostic stop and loop counts across plain Qwen, Round 1, unbounded and bounded MoSV | `README.md` ("MoSV-Qwen3-4B-Writing"); `release/MoSV-Qwen3-4B-Writing/README.md`; `paper/mosv.md` section 5 (`F-13`, `F-14`); `docs/LOCKED_FIXES.md` `F-13` and `F-14`; `TICKETS.md` `T-007` |

## MoSV-Qwen3-4B-Coder (released 2026-12-02, an earlier version of the method)

| File | Model | What it holds | Cited by |
|---|---|---|---|
| `coder_qwen3_4b.json` | MoSV-Qwen3-4B-Coder (Qwen3-4B; debugging, performance, security) | Test on 40 held-out prompts per topic: behavior and guard base vs MoSV, better / worse / same, mean tokens, cut-off answers; held-out loss; router text counts and fit time | `README.md` "Earlier models"; the same numbers are on the card `release/MoSV-Qwen3-4B-Coder/README.md`. The current `paper/mosv.md` does not quote this file; the paper that did (its section 6.3) is in git history, before commit `43118aa` |

## Released v6.0.1 models

### MoSV-Gemma-4-12B v6.0.1 (teaching, debugging, story)

| File or group | What it holds | Cited by |
|---|---|---|
| `v6_0_1_gate_story_v2.json` | Headroom gate, 60 dev prompts per topic: plain, told and Haiku answers, per check | `docs/history/V6_GEMMA.md` 5.2 (the table shown there) |
| `v6_0_1_gate.json` | The other 60-prompt gate run. Its told levels are the "ceiling" on the card (teaching 0.99, story 0.83, debugging 0.58) | `docs/history/V6_GEMMA.md` 5.6, `docs/history/REFERENCE.md`, `paper/archive/paper_v6_0_1.md` |
| `v6_0_1_gate_guides_v1.json`, `v6_0_1_gate_guides_v2_20prompts.json` | The first two gate runs, 20 prompts per topic, with earlier versions of the rules | `docs/history/V6_GEMMA.md` 5.3 |
| `v6_0_1_data.json` | Building the training set: 300 prompts per topic, how many answers were kept and why the others were dropped | `docs/history/V6_GEMMA.md` 5.4 and 5.6, `docs/history/REFERENCE.md`, `paper/archive/paper_v6_0_1.md` |
| `v6_0_1_eval_dev_gemma_v601_steer_0025.json` ... `_0117.json` (5 files) | Dev, 60 prompts per topic, one file per checkpoint: used to pick checkpoint 100 | `docs/history/V6_GEMMA.md` 5.6, `paper/archive/paper_v6_0_1.md` 4.1 |
| `v6_0_1_eval_test_gemma_v601_steer_0100.json` | **The locked test** of the released checkpoint: 257 judged prompts, six topics | the card `release/MoSV-Gemma-4-12B-v6.0.1/README.md` (its numbers), `docs/history/V6_GEMMA.md` 5.6, `README.md` "Earlier models", `paper/archive/paper_v6_0_1.md` 4.2 |
| `v6_0_1_verify_upd100.json` | The experts measured inside llama.cpp and in PyTorch on 24 prompts | the card, `docs/history/V6_GEMMA.md` 5.6, `paper/archive/paper_v6_0_1.md` 4.3 |
| `v6_0_1_demo.md` | Chat demo, base vs MoSV, hand-written prompts, full answers | the card, `docs/history/V6_GEMMA.md`, `paper/archive/paper_v6_0_1.md` |
| `speed_v6_0_1/` (`README.md`, `speed.json`, `outputs.md`) | Speed test on one and two cards: tables, every request with its timings, every answer. The raw llama.cpp logs are not in git | the card (link), `docs/history/V6_GEMMA.md` 5.7, `paper/archive/paper_v6_0_1.md` 4.4 |

### MoSV-Qwen3-4B v6.0.1 (debugging, system design)

| File | What it holds | Cited by |
|---|---|---|
| `qwen4b_gate.json` | Headroom gate, 60 dev prompts per topic | `docs/history/QWEN3_4B_V6_0_1.md` section 7 |
| `qwen4b_data.json` | Building the training set: 300 prompts per topic, kept 174 (debugging) and 213 (system design) | `docs/history/QWEN3_4B_V6_0_1.md` section 7 |
| `qwen4b_eval_dev_qwen_sd_dbg_steer_0069.json` | Dev, 60 prompts per topic, six topics | `docs/history/QWEN3_4B_V6_0_1.md` section 7 |
| `qwen4b_eval_test_qwen_sd_dbg_steer_0069.json` | **The test** of the released checkpoint: the locked prompts of five topics (43 each) and 60 system-design prompts | the card `release/MoSV-Qwen3-4B-v6.0.1/README.md` (its numbers), `docs/history/QWEN3_4B_V6_0_1.md` section 7, `README.md` "Earlier models" |

The side-by-side PDF of every test answer is not in git, because it shows locked test prompts. It is in the model's
Hugging Face repo.

## Older generations (v4, v5, v6.0)

| File | Generation, model | What it holds | Cited by |
|---|---|---|---|
| `v4_switches.txt` | v4, Qwen3-4B | Every expert switch inside the answers of three mixed-topic test chats, with the text around it | `docs/history/V4_MOE.md`, `paper/archive/paper_v4.md` |
| `locked_v5/engineering.json` | v5, Bonsai-4B | The lock of the v5 engineering test: 300 prompt ids and a sha256. No code on `main` reads it | `docs/history/V5_BONSAI.md` |
| `v5_engineering_test_scores.json` | v5, Bonsai-4B | Locked test, 1-5 scores, base vs checkpoint 100, overall and per source | `docs/history/V5_BONSAI.md` |
| `v5_run_log.txt` | v5, Bonsai-4B | The shipped file answering three short prompts in llama.cpp | `docs/history/V5_BONSAI.md` |
| `v5_verify_upd100.json` | v5, Bonsai-4B | Checkpoint 100 compared in PyTorch and in llama.cpp | `docs/history/V5_BONSAI.md` |
| `v6_gemma12b_base_scores.json` | v6.0, Gemma 4 12B | Plain Gemma on the locked 300 prompts, 1-5 scores (overall 3.43) | the number is quoted in `docs/history/V6_GEMMA.md` section 1 |
| `locked_v6.json` | v6.0, Gemma 4 12B; the same test was used for both v6.0.1 models | The lock of the 300-prompt test: prompt ids per topic and a sha256. No code on `main` reads it | `docs/history/REFERENCE.md`, `docs/history/QWEN3_4B_V6_0_1.md` |
