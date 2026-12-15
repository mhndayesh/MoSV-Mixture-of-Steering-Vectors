# Locked fixes

Mistakes this project made, what fixed them, and what stops each one from coming back. A fix is **locked** only when a
full run has succeeded with it and a test or a guard in the code holds it. Until then it says **proven on a sample**.

Rule for new entries: symptom with its numbers, cause in one sentence, the fix, the proof, the guard. No entry without
a guard.

## The rule these mistakes taught

**Run the new code on a small part of the data before a run of hours.** Two router bugs cost about 3 hours of full
runs; the second was found in 10 minutes on 7,000 texts.

```
python -m mosv.train --run check --router-only --router-data FOLDER --router-sample 7000
```

The trainer prints `router: WEAK layer L prompt|answer CLASS: N%` for each class routed right less than half the time
(`mosv/router.py`, `weak_spots`). It prints them twice: after the router fit of step 1, and after the router tune,
there measured with the experts on. Read the first lines before training experts on that router.

## F-1 Router pieces were written sorted by text length

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | Gemma 4 12B, 8 classes, first layer: 0.4 % to 79 % of held-out prompt tokens routed right per class (teaching 0.4 %, performance 5 %, security 9 %). Run `router_g6`. |
| Cause | To keep memory flat, hidden states go to disk in 2.5 GB pieces. Texts were read sorted by length, so each piece held one kind of text. The fit reads piece after piece and forgot the earlier ones. |
| Fix | The batches (like-length texts, for a fast forward pass) are written in random order: `router.mixed_batches`. |
| Proof | Qwen3-4B, same data, run `router_all`: 69-94 % of prompt tokens right per class at all three layers. |
| Guard | `tests/test_method.py::test_router_batches_reach_the_disk_mixed_not_sorted_by_length` |

## F-2 Gemma's router was fitted on numbers too small for the settings

| | |
|---|---|
| Status | **Locked** (2026-12-02): full runs `router_g8` (Gemma) and `router_all2` (Qwen) |
| Symptom | With F-1 fixed, Gemma was still weak (run `router_g7`): first layer 1-68 % per class, later layers 40-87 %, while Qwen got 69-94 % on the same data. More steps did not help (43 % -> 45 % of fitted tokens right). |
| Cause | Gemma hands its router vectors of length 1: each number is about 1/sqrt(3840) = 0.016. The learning rate and the weight penalty were set for Qwen's much larger inputs, so Gemma's router could not grow strong enough weights. |
| Fix | The fit scales each layer's inputs to size 1 (`Store.unit_scale`) and folds the scale into the saved matrix. It is the same linear map, so the GGUF and llama.cpp need nothing new. Both models are fitted this way. |
| Proof | Sample (Gemma, 7,000 texts), share of fitted tokens right: layer 12 43 % -> 77 %, layer 24 76 % -> 92 %, layer 36 80 % -> 92 %. Full run (78,620 texts), held-out prompt tokens right per class: layer 12 1-68 % -> 55-88 %, layer 24 40-87 % -> 67-93 %, layer 36 45-86 % -> 63-91 %. Qwen with the same code is unchanged: 69-94 % before and after. |
| Guard | `tests/test_method.py::test_router_store_gives_the_scale_that_makes_its_inputs_size_one`; the `router: WEAK` lines after every fit. |

## F-3 The new performance rules were saved under the wrong name

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | Base Gemma, told the rules, showed all four performance habits in only 48 % of 250 answers; the weakest habit in 61 %. |
| Cause | The rewritten rules were added to the dict of the six older branches as a second `"performance"` key. Python keeps the last key, and the two-group rules that the code uses were never changed. |
| Fix | The rules are in `GROUPS["performance"]` (`mosv/branches.py`); the duplicate keys are gone. The 250 answers were written again. |
| Proof | Same 250 prompts with the right rules: all four habits in 68 %, weakest habit 78 %. |
| Guard | `tests/test_released_topics.py::test_no_rule_set_is_written_twice` (no dict in `branches.py` may repeat a key) |

## F-4 "Better on X % of prompts" counted a tie as half a win

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | Cards and docs said MoSV-Gemma-4-12B-v6.0.1 was "better on 98 % / 81 % / 62 %" of teaching, debugging and story prompts. Strictly better: 41, 29 and 17 of 43 (95 %, 67 %, 40 %); worse on 0, 2, 7. |
| Cause | The old evaluation script reported (wins + half of ties) / prompts under the label "better on". |
| Fix | That script is removed. `mosv.compare` reports better / worse / same as counts. Every card and doc was corrected (`release/`, `docs/history/`, `results/README.md`). |
| Proof | Counts recomputed from the saved per-prompt checks of all three released models. |
| Guard | `tests/test_own_model.py` checks the fields `mosv.compare` writes; `results/README.md` states the rule: counts, never a share that mixes in ties. |

## F-5 The tests failed after following the quickstart

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | `python -m pytest` failed once `MOSV_MODEL=qwen4b` was set (quickstart step 4, "Settings: `mosv.toml`") or a `topics.toml` was in the repo root (step 5, "Say what to teach: `topics.toml`"). |
| Cause | Two tests read the user's environment. |
| Fix | `tests/conftest.py` gives every test run the same clean settings. |
| Proof | 59 passed three ways: plain, with `MOSV_MODEL=qwen4b`, with a root `topics.toml`. |
| Guard | `tests/conftest.py` itself. |

## F-6 Writing answers on Gemma 12B spilled out of the card

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | 13 + 16 parallel answers (the numbers of the older Gemma setup) on Gemma 12B's QAT file: 1.19 / 0.79 GB spilled into shared memory and 59 GB of RAM in use. |
| Cause | Gemma 12B needs far more memory per answer than Qwen3-4B, and with the model file mapped each server also held about 19 GB of RAM. |
| Fix | Per-model settings: `slots = [6, 8]` and `server_flags = ["--no-mmap"]` for `gemma12b` (`mosv/model.py`, `mosv.toml`). |
| Proof | 500 + 114 + 250 answers written with shared memory at its resting level (0.40 / 0.15 GB). |
| Guard | The numbers are the model's built-in defaults in `mosv/model.py`. Note: `--no-mmap` is a flag of the llama.cpp build used here; upstream llama.cpp names it differently (see `docs/QUICKSTART.md`). |

## F-7 A router fitted on the router data alone hardly knew security answers

| | |
|---|---|
| Status | **Locked** for Qwen (2026-12-02, run `all7c`). On Gemma it holds at layers 24 and 36; layer 12 stays weak: 39 % of held-out security answer tokens right |
| Symptom | Routers fitted with `--router-only` on the 78,620-text data sent held-out security *answer* tokens to the security expert 5 % (Gemma, layer 12), 54 % (Gemma, layers 24 and 36) and 56-62 % (Qwen) of the time, while every other class's answers were at 63-100 %. The trainer's `router: WEAK` line named it. |
| Cause | The router data has 9,905 security texts, and only 27 of them have an answer. When the model runs, most routed tokens are answer tokens. |
| Fix | Fit the router in the same command that trains the experts (`--data FILE --router-data FOLDER`): step 1 then also reads the run's own training answers, which is the pipeline's normal path. `--router-only` plus `--reuse-router` skips them. |
| Proof | Qwen, router fitted with its own 630 training answers (run `all7c`): security answers 56-62 % -> 86-91 % at the three layers; no class under 50 %. Gemma, router fitted with the run's own training answers (run `g_all7`; the final run `g_all7b` reused that router, and `results/mosv_gemma4_12b.json` records it under `router.held_out_accuracy`): security answers 5 % / 54 % / 54 % -> 39 % / 87 % / 87 % at layers 12 / 24 / 36. Layer 12 is still under 50 %, the only class and layer that is; measured with the experts on it is 41 % (`router_tune.before`). The router-only numbers above stay as the comparison. |
| Guard | `router: WEAK` lines after every fit (`router.weak_spots`); `docs/ROUTER_PIPELINE.md` says which path includes the answers. |

## F-8 A run on the display card spilled into system RAM and crawled

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | The router tune of Qwen3-4B on the card that drives the display wrote no data for 66 minutes. That card showed 4.87 GB of shared (spilled) memory; its resting level is 0.34 GB. |
| Cause | Two things together. The trainer may take 90 % of the card (14.4 GB of 16), but other programs already held 3.6 GB there. And the router fit did not hand the memory of its data pieces back before the next pass, so PyTorch kept the full 14.4 GB. |
| Fix | `--memory-share` (give 0.70 on the display card): past it the run stops instead of spilling. The router fit and measure release the card's memory when they end (`torch.cuda.empty_cache()` in `mosv/router.py`). |
| Proof | Full runs on the display card ended with no spill under caps between 0.62 and 0.70 (`--memory-share`; the values are in the runs' logs, which are not in git): the Qwen3-4B expert runs `all7c` and `all7d` and the router tune after each. One capped run was too big: the first try of `all7c` at 0.70 stopped at once with an out-of-memory error instead of spilling. F-9 is that run and what fixed it. |
| Guard | The cap makes a too-big run fail at once instead of crawling. Check for a spill in the first minutes of any run on the display card (Task Manager, GPU, "Shared GPU memory"). |

## F-9 A router fit died at its last step and its 35 minutes of reading seemed lost

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | Qwen3-4B, run `all7c`, display card capped at 0.70: after all texts were read, the final check loaded a whole held-out piece onto the card in full precision (1.56 GB at once) and the run stopped with an out-of-memory error. |
| Cause | The check computed a full piece at once, and the fit was one function with the reading, so a failure in the fit threw the reading away. |
| Fix | The check runs in parts of 65,536 rows (`router.routed`). The fit is its own function that needs no model (`router.fit_pieces`), and the pieces on disk can be opened again (`Store.reopen`). |
| Proof | The same run was finished from its pieces in 144 s with 1.19 GB of card memory, and no text was read again. |
| Guard | `tests/test_method.py::test_router_store_can_be_reopened_from_disk` |

## F-10 Topics were trained without checking what their rules cost

| | |
|---|---|
| Status | **Guard built, fix not applied** (2026-12-02): the two current models were trained before the gate existed. Run afterwards, the gate flags three of Gemma's topics and, over all email prompts mixed, does not flag professional_email, the topic with the largest guard loss. The cause of that loss and the fix that makes the gate catch it are in F-12. See `TICKETS.md` T-006 |
| Symptom | MoSV-Gemma-4-12B showed the trained habits more often than base Gemma on 186 of 286 test prompts, but passed the guard less often. Numbers from `results/mosv_gemma4_12b.json`. The test before the router tune (`test`): 231 guard passes against 252; the loss sat in three topics: security 34 -> 24 of 34, professional_email 42 -> 35 of 43, explanation 32 -> 25 of 43. The final test, after the tune (`test_after_router_tune`): again 186 of 286, and 241 guard passes against 252: professional_email 42 -> 34 of 43, performance 30 -> 24 of 40, explanation 32 -> 31 of 43, security 34 -> 33 of 34. The two tests use the same experts, so single topics move by several prompts from one judging to the next; professional_email is the loss that shows in both. |
| Cause | Established: see F-12. The experts learn the answers the base model writes when told a topic's rules. On the same 40 training prompts per topic (the gate, `data_review/gemma12b/gate_rules1.json`), the told answers passed the guard less often than the plain ones for security (37 -> 34 of 40), explanation (30 -> 25) and performance (31 -> 27), not for professional_email (31 -> 31). Email is the topic with the clearest guard loss in the test (42 -> 34 of 43 final; 42 -> 35 before the tune). This entry first said the cause of the email loss was not known. It is known now (F-12): the 40 email prompts are of two kinds, the rules help one and hurt the other, and the mixed number hid it. Keeping only told answers that pass the guard did not prevent the loss. An earlier version of the method had this check (the "gate"); it was dropped when training became direct. |
| Fix | `python -m mosv.gate`: before any answers are written for training, the base model answers some training prompts plain and told; a topic is trained only when the habits rise and the guard holds. Rules that fail are rewritten and gated again, or the topic is left out. Since F-12 the gate runs inside `mosv.make_answers --check`, and a topic that fails gets no training answers. |
| Proof | Partial: the gate flags some of the loss, not all of it. Qwen3-4B, 40 training prompts per topic: debugging, performance, professional_email, security and teaching pass; explanation fails (guard 0.65 -> 0.48) and story fails (0.93 -> 0.78). Explanation's trained expert indeed did not gain on the guard (26 -> 24 of 43 in the final test, `results/mosv_qwen3_4b.json`); story's guard did not fall on the test (37 -> 38 of 43). Gemma 4 12B, the same prompts, with F-11 fixed: debugging, professional_email, story and teaching pass; explanation (guard 0.75 -> 0.63), performance (0.78 -> 0.68) and security (0.93 -> 0.85) fail, all three on the guard. In Gemma's final test (`results/mosv_gemma4_12b.json`) the four passing topics went from 156 to 153 guard passes of 169, the three failing ones from 96 to 88 of 117. Over all 40 email prompts mixed, the gate does not flag professional_email (42 -> 34 of 43), the topic with the largest guard loss. With the email prompts gated by kind it fails (F-12). |
| Guard | `tests/test_own_model.py::test_the_gate_passes_only_when_habits_rise_and_the_guard_holds`; the gate is step 7 of the quickstart ("Check the rules first: the gate"), before any training answer is written, and since F-12 it is the default of `mosv.make_answers --check`. |

## F-11 The gate failed a habit gain of exactly its limit

| | |
|---|---|
| Status | **Locked** (2026-12-02) |
| Symptom | The gate failed Gemma 4 12B's professional_email on the habits: 0.5875 plain, 0.6875 told, a gain of exactly 0.10, which is the limit. The docs then said that the gate fails four of Gemma's topics and that those four hold the whole guard loss of the test. |
| Cause | `verdict` rounded the two means to three decimals before it compared them. 0.688 - 0.588 is 0.0999... in floating point, under 0.10. |
| Fix | The gate decides on the exact means, with a slack of 1e-9 on both limits; its report still shows the rounded numbers (`mosv/gate.py`, `verdict`). |
| Proof | Gemma 4 12B, the same verdicts (`data_review/gemma12b/gate_rules1.json`): debugging, professional_email, story and teaching pass; explanation, performance and security fail, all three on the guard. Qwen3-4B's gate result is unchanged by the fix. The claims built on the wrong result are corrected in F-10 and in `TICKETS.md` T-006. |
| Guard | `tests/test_own_model.py::test_the_gate_passes_a_habit_gain_of_exactly_its_limit` |

## F-12 The model copies what the rules cost, and nothing stopped that

| | |
|---|---|
| Status | **Locked in the pipeline** (2026-12-02); the published models were trained before it |
| Symptom | MoSV-Gemma-4-12B passes the guard less often than base Gemma: 241 against 252 of 286 answers on the final test. Professional email lost most (42 -> 34 of 43), yet the gate passed that topic (guard 31 -> 31 of 40, F-10). Found after publication, 2026-12-02 late. |
| Cause | The experts copy the answers the base model writes when it is told a topic's rules. Rules that make those answers less sound give a model that is less sound. The pipeline did not measure what the rules cost before training, and keeping only told answers that pass the guard cannot remove it: that picks the prompts where the style happened to fit, and the model learns the style and uses it on every prompt. A check that averages over different kinds of prompts can hide the cost. The three measurements are under this table. |
| Fix | Three changes (commit `ad63983`). (a) `python -m mosv.make_answers --check` runs the gate first, on 40 prompts per topic by default (`--gate-prompts N`). A topic whose rules fail gets no training answers and a message. `--no-gate` skips the gate; without `--check` it prints that nothing is gated. The told answers the gate wrote are reused. It writes `<out>_gate.json`. (b) A prompt may carry a `"group"` (its source or form). The gate reports each group, and a topic also fails when one group loses the guard: it falls by more than 0.05 and on at least 2 answers. (c) `python -m mosv.compare --check` prints `GUARD FELL on <topic>` and stores `guard_fell` in the report when the model passes the guard on clearly fewer answers than the base model: at least 2 answers and 5 % of the topic's prompts. |
| Proof | The saved gate answers, with the email prompts given the groups `template` and `real-user` (`data_review/gemma12b/gate_groups.json`, `data_review/qwen4b/gate_groups.json`). Gemma 4 12B email now **fails**: real-user 0.579 -> 0.684 of 19; template 0.952 -> 0.857 of 21, which loses the guard. Qwen3-4B email still passes: real-user 0.632 -> 0.632; template 1.0 -> 0.952. That matches its test (41 -> 40 of 43). 70 tests pass. |
| Guard | `tests/test_own_model.py::test_the_gate_fails_a_topic_when_one_kind_of_prompt_loses_the_guard`; `tests/test_own_model.py::test_the_report_flags_a_topic_whose_guard_fell`; the gate is the default of `mosv.make_answers --check`. |

**What the fix does not do.** It does not change the published models, and it does not write better rules. The rules
of the topics that fail still have to be rewritten and gated again (`TICKETS.md` T-006).

**The measurements.** All three are a diagnosis run after the test, on files under the private `data_review/`
folder, which is not in git (`diag_told_test.*`, `diag_rejudge_*`, `gate_groups.*` in `data_review/gemma12b/` and
`data_review/qwen4b/`).

**1. The base model told the rules, on the same 286 test prompts.** Judged like every other answer. This is a
diagnosis, not training data. Guard passes:

| Topic | Prompts | Qwen3-4B plain / told / trained | Gemma 4 12B plain / told / trained |
|---|---|---|---|
| debugging | 40 | 40 / 40 / 40 | 37 / 40 / 40 |
| explanation | 43 | 26 / 25 / 24 | 32 / 30 / 31 |
| performance | 40 | 19 / 25 / 26 | 30 / 31 / 24 |
| professional_email | 43 | 41 / 42 / 40 | 42 / 34 / 34 |
| security | 34 | 24 / 29 / 30 | 34 / 26 / 33 |
| story | 43 | 37 / 35 / 38 | 41 / 41 / 40 |
| teaching | 43 | 19 / 29 / 29 | 36 / 36 / 39 |
| **All** | 286 | 206 / 225 / 227 | 252 / 238 / 241 |

Habit scores, told / trained:

| Topic | Qwen3-4B | Gemma 4 12B |
|---|---|---|
| debugging | 0.57 / 0.49 | 0.63 / 0.61 |
| explanation | 0.73 / 0.70 | 0.70 / 0.52 |
| performance | 0.91 / 0.88 | 0.91 / 0.71 |
| professional_email | 0.80 / 0.85 | 0.72 / 0.81 |
| security | 0.88 / 0.87 | 0.99 / 0.71 |
| story | 0.67 / 0.53 | 0.78 / 0.82 |
| teaching | 0.96 / 0.98 | 0.99 / 0.99 |

- The trained model does what the base model does when told the rules, in total and mostly topic by topic.
- Email on Gemma: 42 plain, 34 told, 34 trained. The whole loss is already in the told answers.
- Not everything matches. Gemma performance is 31 told and 24 trained: the trained model is below its teacher there,
  with weaker habits. This gap is not explained. Gemma security is 26 told and 33 trained.

**2. Judge noise.** The same Gemma answers were judged a second time. Base: 252, then 252. Trained: 241, then 246.
14 and 13 of 286 guard verdicts flipped (about 5 %). In both rounds the trained model is below base on email
(42 -> 34, then 42 -> 36) and on performance (30 -> 24, then 31 -> 26). The other topics are within that noise.

**3. Email on Gemma, by kind of prompt.** All 43 test email prompts are of one template.

- Told emails rarely end with a sign-off: 21 of 100 on template prompts, 1 of 100 on real-user prompts (a phrase
  count). The judge passed the guard for 66 of those template emails without one.
- Told template emails passed the guard 80 of 100 times. Plain ones passed 42 of 43 on the test.
- In the gate's 40 email prompts the two kinds went opposite ways. Real-user requests: 11 -> 13 of 19, the rules
  help. Template requests: 20 -> 18 of 21, the rules hurt. Mixed: 78 % -> 78 %, so the topic passed the gate.
- The trained model's test emails: a sign-off in 14 of 43 (base 43), guard 34 of 43.

## F-13 Unconstrained Qwen3 experts grew cubically on large runs and caused generation loops

| | |
|---|---|
| Status | **Locked** (2026-12-06) |
| Symptom | Qwen3-4B trained jointly for 2,795 steps on 44,718 story pairs (`story-full-20261206`): 2 of 27 diagnostic prompts looped indefinitely, whereas the 100-step `all7d` run (833 pairs) had 0 loops. Per-expert cubic product `\|\|gate\|\| * \|\|up\|\| * \|\|down\|\|` at layer 18 climbed from ~950 in `all7d` to ~13,500 at step 2,000 (1 loop) and ~20,255 at step 2,795 (2 loops). |
| Cause | Unlike `GemmaSteer` (which RMS-normalises each expert's output before multiplying by `w2`), Qwen3's `hy_v3` architecture adds `silu(x @ gate) * (x @ up) @ down` raw, so long runs push all three matrices outward together and overpower the shared MLP, suppressing `<\|im_end\|>`. |
| Fix | Scale-invariant per-expert Frobenius max-norm projection (`Steer.clamp_norms_`: `gate_cap = 0.025 * sqrt(ff * width)`, `down_cap = 0.16 * sqrt(width)`) in `mosv/experts_qwen3.py`, called after `opt.step()` in `mosv/train.py` (`--weight-decay 0.01`). `hy_v3` GGUF export needs no `llama.cpp` change (`training == shipping`). |
| Proof | On the same 27 uncapped diagnostic prompts (`llama-server` Vulkan, seed 42), bounding the 8-class checkpoint moved natural stops from 25 / 27 (2 loops) to **27 / 27 (0 loops, 0 preambles)** — matching plain Qwen3-4B's 27 / 27 while obeying tight length and format constraints. 74 tests pass. |
| Guard | `tests/test_experts_qwen3.py::TestSteer::test_expert_norms_are_bounded_and_hook_matches_gguf_export` |

## F-14 Prompt-only `none` rows skewed router class weights across the chat-template boundary

| | |
|---|---|
| Status | **Locked** (2026-12-06) |
| Symptom | With 44,132 prompt-only `none` rows and answer-heavy creative rows, a single global inverse-frequency class weight sent held-out `none` *answer* tokens to `none` only 44.2 % of the time at layer 9 (`story-router-20261205-resumed`). |
| Cause | `router.fit_pieces` balanced class counts over prompt and answer tokens pooled together, under-weighting `none` in the answer region and over-weighting it in the prompt region. |
| Fix | `router.fit_pieces` computes inverse-frequency class weights separately for prompt tokens (`answer == 0`) and answer tokens (`answer == 1`), and `router.stratify_rows` (`--router-per-class`) prioritizes answered rows when capping large classes; `MemStore` (`--router-in-ram`) and `fit_sequential_in_ram` fit L9 -> L18 -> L27 in RAM without disk shards. |
| Proof | Full 97k router (`story-full-20261206`): `none` answer accuracy rose to 94.0 % / 99.0 % / 96.2 % at layers 9 / 18 / 27; sequential 8-class router (`13,345` fit / `1,603` held, experts active): 97.5 % / 99.6 % / 99.5 % `none` answer accuracy, 87.9 % three-layer agreement-and-right, 0 weak spots. |
| Guard | `tests/test_method.py::test_mem_store_matches_disk_store_without_writing_files`, `tests/test_method.py::test_stratify_rows_caps_large_classes_and_prioritizes_answered_rows` |

## F-15 Creative router domain-mismatch bug, story-level genre overlap, and 19th-century vs. modern POV shortcut

| | |
|---|---|
| Status | **Locked** (2026-12-09) |
| Symptom | (1) Reusing `checkpoints/qwen4b/router.pt` (`['none', 'debugging', 'system_design']`) for creative RL routed 99.4–99.9 % of EQ-Bench story tokens to `none`. (2) A 5-way story-level genre router (`speculative_world`, `literary_narrative`, `first_person_voice`, `dialogue_drama`) achieved only 31–57 % creative accuracy because POV, quotes, and genre overlap within stories. (3) Fitting POV on 83 % public-domain Gutenberg 3rd-person stories caused modern 3rd-person EQ-Bench stories (`**Bold Title**`, em-dashes, sci-fi diction) to misroute to `first_person` (52.6 % L18 3rd-person accuracy). |
| Cause | Linear gates separate local token hidden states, not whole-story labels, and latch onto era/formatting shortcuts whenever one POV class has a higher human-to-modern ratio than another. |
| Fix | (a) Hard domain-mismatch guard in `mosv.grpo.load_or_project_router` refusing to project non-creative routers onto creative classes. (b) Token-span supervision (`dialogue_spans=True`, `answer_only=True`, `unit_norm=True` hypersphere normalization) in `mosv/router.py` & `mosv/router_creative.py` across 4 orthogonal registers (`none`, `dialogue`, `first_person`, `third_person_narrative`). (c) Exact 1:1 human-to-modern domain symmetry (`600` strict human + `512` contrastive modern Qwen3-4B stories in *both* `first_person` and `third_person_narrative`). |
| Proof | Unseen held-out answer accuracy (`730` texts, `results/creative_v4_4cat_top2_qwen3_4b.json`): `none` 97.9 / 98.4 / 97.3 %, `dialogue` 83.1 / 83.4 / 82.6 %, `third_person_narrative` 80.3 / 84.8 / 88.8 %, `first_person` 75.9 / 80.2 / 81.0 %. Live chat-templated EQ-Bench v3 creative-vs-`none` gate: 99.83 / 99.99 / 99.80 %, with L18 3rd-person jumping +14.5 points (`52.6 % -> 67.1 %`) and `dialogue` reaching `92.4 %`. |
| Guard | `tests/test_audit_fixes.py::test_router_projection_rejects_coding_router_for_story`, `tests/test_audit_fixes.py::test_token_span_dialogue_and_pov_classifier` |

## F-16 Hard Top-1 router misrouting vulnerability and Windows ROCm `rocBLAS` 2-GPU VRAM retention in GRPO

| | |
|---|---|
| Status | **Locked** (2026-12-09) |
| Symptom | (1) With hard Top-1 (`expert_used_count = 1`, `norm = True`), a 51 % / 49 % uncertain token fires a potentially wrong specialist at 100 % weight, and tiny `Q8_0` (`llama.cpp`) vs `bf16` (`PyTorch`) float differences flip borderline tokens across experts during GRPO. (2) Running PyTorch backward and a 2-GPU 35B local judge in one Python process spilled `3.55 GiB` into Windows WDDM shared system RAM because ROCm retains `~2.5–5.5 GiB` of `rocBLAS`/`MIOpen` workspace after `torch.cuda.empty_cache()`. |
| Cause | Discontinuous `argmax` winner-take-all gating has no confidence attenuation near class boundaries; ROCm C++ handle workspaces only release on OS process exit. |
| Fix | (a) Calibrated **Soft Top-2 Confidence Blending** (`SOFTMAX`, `expert_used_count = 2`, `expert_weights_norm = True`) in `mosv/experts_qwen3.py` & `mosv/gguf_qwen3.py` plus Phase A Router Logit Jitter (`--router-jitter 0.08`) in `mosv/grpo.py`: blends Top-2 specialists smoothly on uncertain tokens, attenuates steering automatically when `none` (zero expert) is #2, and keeps Epoch-1 PPO ratios at `0.9983–1.0011` (`clip_frac < 0.004`). (b) Sync-free batched static-shape SwiGLU hook, `0.04s` byte-exact in-place GGUF patching (`gguf_qwen3.patch_inplace`), and isolated `--_gpu-worker` ROCm subprocess updates (`0.02 GiB` post-wave headless VRAM, `0.00 GiB` shared-RAM spill across 12 waves). |
| Proof | On 3-seed × 3-pass EQ-Bench Creative Writing v3 (`576` paired evaluations, `results/creative_v4_4cat_top2_qwen3_4b.json`), 4-expert Soft Top-2 (`v4_mosv_grpo_4cat_top2`) scored **`39.05` vs `36.52` Base (`+2.54`, 95 % CI `[+0.69, +4.33]`, statistically significant, `23W / 9L = 71.9 %`, `96 / 96` clean stops)** — nearly doubling the 2-class Top-1 gain (`+1.37`, CI `[-0.39, +3.16]`) and winning on all 3 seeds (`+5.38`, `+0.72`, `+1.50`). 94 unit tests pass. |
| Guard | `tests/test_grpo.py::test_batched_steer_hook_matches_per_expert_reference_and_dial_zero`, `tests/test_grpo.py::test_fused_target_logprobs_and_gguf_patch_inplace` |

## F-17 Long-horizon (26K-token) SFT logits/attention VRAM bloat, 63 GB RAM offload spill, and two-chapter `max_new` cutoff

| | |
|---|---|
| Status | **Locked** (2026-12-10) |
| Symptom | (1) Naive chunked cross-entropy (`total_loss = total_loss + F.cross_entropy(logits_chunk, ...)`) retained all chunks' `[chunk, 151936]` fp32 logits in the autograd graph (`10.27 GiB` on `16,903` target tokens); combined with `save_on_cpu()` RAM offload and holding 6,172 tokenized Python lists per process, system RAM climbed to `63 GiB`. (2) Stock HF Python `Qwen3RMSNorm` (`1.18 GiB` fp32 `q_norm` buffers) + `repeat_kv` (`0.78 GiB`) + untiled `[T, 9728]` SwiGLU (`1.87 GiB`) pushed the `25,151`-token max example past Windows WDDM's ~13.6 GiB physical resident threshold (`400s` PCIe thrashing). (3) `265 / 332` `TWO_CHAPTERS_TOGETHER` rows had reference lengths exceeding `max_new`, risking premature evaluator truncation. |
| Cause | Deferred `.backward()` across summed logits chunks prevents freeing per-chunk vocab buffers; Python RMSNorm and 4× KV expansion materialize huge `[T, 32, 128]` autograd tensors at 25K context. |
| Fix | (a) `streaming_lm_head_ce_backward` (`chunk_size=128`, `74 MiB` peak, bit-exact `0.0` bf16 grad diff) + `install_fast_qwen3_kernels` (PyTorch C++ `F.rms_norm`, native `enable_gqa=True` SDPA, `_TiledFrozenMLP` `tile=2048`) + `no_grad` on prefix Layers `0..8` in `mosv/sft_experts.py`, with `save_on_cpu()` removed completely. (b) Proactive `torch.cuda.empty_cache()` around `>13,000`-token examples and at step boundaries + `13.6 / 13.2 GiB` hard allocator caps so PyTorch recycles variable-length cached blocks instead of letting `reserved` drift past Windows WDDM's ~13.8 GiB eviction cliff (`563s` PCIe stall). (c) Disk-backed memmap token cache (`DiskTokenDataset`) + bounded 2-batch CPU `BatchPrefetcher` + `SharedGradReducer` (`multiprocessing.shared_memory`, symmetric `AdamW`, calibrated LPT cost balancing, Windows `OwnedJob`). (d) Raised `slot_ctx=26624` and scaled `max_new` with `reference_words` in `mosv/eval_novel_v5.py`. |
| Proof | Single-card `25,151`-token max example (`2ed08f14a1_2CH_2_3`): **`12.59 GiB` alloc (`12.67 GiB` reserved, `< 13.50 GiB` display-card cap) in `29.08s`** (vs `400.23s`), `1.39 GiB` process RAM; `17,418`-token (`16,903` target) example: **`11.17 GiB` in `14.05s` (`1,203` tgt tok/s on 1 card)**. Dual-replica 3-step benchmark (`48` chapters): **`1,125–1,415` tgt tok/s (`31.5–32.1s`/step)**, `wait=0.41–1.73s`, `sync=46.0–50.2ms`, `vram=10.16–10.50 / 10.01–10.17 GiB`, `ram=1.55 + 1.55 GiB`, **`replica_max_diff = 0.0e+00`**. On the live production run, adding proactive `empty_cache()` + `13.6 / 13.2 GiB` WDDM allocator caps cut Step 219 from **`563.5s` (`112` tgt tok/s) → `43.8s` (`1,441` tgt tok/s, `12.9×` speedup, `0.00s` wait)**. |
| Guard | `tests/test_sft_experts.py`, `SharedGradReducer.verify_weight_parity` (`max_diff == 0.0`), `docs/SFT_EXPERTS_2REPLICA.md`. |

## F-18 `hy_v3` MoSV GGUF `ROCm q4_0` KV-cache state corruption and Qwen3 thinking-mode sampling loops

| | |
|---|---|
| Status | **Locked** (2026-12-10) |
| Symptom | Generating multi-thousand-token chapters from `hy_v3` MoSV GGUFs on LM Studio's `ROCm` `llama-server` with `--cache-type-k q4_0 --cache-type-v q4_0` and `generation_config.json`'s thinking-mode sampler (`temperature=1.0, top_p=0.95, repeat_penalty=1.0`) caused `6–7 / 8` long chapters to enter repetition loops past ~1,500 tokens. |
| Cause | (1) `q4_0` KV quantization on the `ROCm` backend degrades long-context attention keys when `hy_v3` extra experts add residual steering across `Layers 9, 18, 27`. (2) `Qwen3-4B`'s `generation_config.json` ships thinking-mode sampling (`temp=1.0, repeat_penalty=1.0`), which over-samples low-probability tails when `enable_thinking=False`. |
| Fix | Always serve `hy_v3` MoSV GGUFs on **`Vulkan` `llama-server` (`C:/llm/tq-vulkan/build/bin/llama-server.exe`) with `kv="q8_0"`** (or `q8_0`/`f16` KV in LM Studio) and standard Qwen3 non-thinking story sampling (`temperature=0.75, top_k=20, top_p=0.85, min_p=0.05, repeat_penalty=1.05, presence_penalty=0.2, dry_multiplier=0.8`) at `dial = 1.0`, with `os.environ.setdefault("MOSV_MODEL", "qwen4b")` so `TARGET.stop` is `<\|im_end\|>` rather than Gemma's `<end_of_turn>`. Enforced directly in `mosv/eval_novel_v5.py`. |
| Proof | Switching to `Vulkan + q8_0` KV + non-thinking + `DRY=0.8` eliminated loops (`0 / 8` loops across Base, Round-1 `SFT-v2`, and Round-2 `SFT-v3`), and Round-2 `SFT-v3` beat **both Base (`5W / 3L`, `+1.45` vs `+1.16` Net Reward) and Round-1 `SFT-v2` (`5W / 3L`, `+1.45` vs `+1.31`)**, cutting AI-prose habits by **`-93 %` (`0.10` vs `1.41` Base, and half of Round 1's `0.22`)** while lifting Voice (`3.12 -> 3.62 -> 3.81`) and Continuity (`2.81 -> 2.88 -> 3.25`) (`results/samples/sft_v3_vs_v2_vs_base_comparison.json`). |
| Guard | `tests/test_sft_experts.py::test_eval_novel_v5_enforces_vulkan_q8_kv_and_non_thinking_sampling` |

## F-19 SwiGLU `up/down` scale collapse under `down`-only envelope projection (`Qwen4-35B-A3B`)

| | |
|---|---|
| Status | **Locked** (2026-12-15) |
| Symptom | Internal audit of `Qwen4-35B-A3B` Run 4 (`steer_qwen4_routed_env8.pt`) showed `||up|| = 15.23` vs `||down|| = 0.002` (`max|down| = 1e-5`, below `fp16` normal floor `6.1e-5`) at `L37`, and `grad_norm` drifting from `0.28 → 11.86` with `eval_loss` plateauing after step 25 (`2.2152 → 2.2127`). |
| Cause | `Steer.project_envelope_()` and `calibrate_envelope()` only multiplied `down` by `target / ratio`, while `AdamW` kept pushing `up` toward `gate_cap`, creating a `7,500×` SwiGLU gauge imbalance (`HUGE_up × TINY_down = 8%`). |
| Fix | (a) Scale **both `up` and `down` by `sqrt(scale)`** inside `Steer.project_envelope_()` and `calibrate_envelope()` (`mosv/experts_qwen3.py`). (b) Added lossless `Steer.rebalance_()` (`s = sqrt(||down|| / ||up||)`, `up *= s`, `down /= s`) to equalize `||up|| == ||down||` before any `fp16` / `Q4_K` GGUF export. (c) Eliminated per-layer `.item()` CUDA sync stalls in `Steer._hook` via `sync_envelope_ratios()`. |
| Proof | On the v1 `Qwen4-35B-A3B` checkpoint (`L14..L37`), `rebalance_()` preserved exact float32 output (`rel_diff = 2.1e-7`), raised `L37 max|down|` by `90×` (`0.00001 → 0.00091`), and cut `fp16` relative error `5.4×` (`0.29% → 0.054%`). Full 250-step v2 `allclean` run (`results/qwen4_35b_v2_env8_sweep.json`) held exact `||up|| / ||down|| = 1.000`, `0/1,536` dead neurons, `grad_norm` median `0.3957` (`max 1.7667`), and `eval16 = 2.2633` (`ppl 9.61`, `-1.56 PPL` vs Base). |
| Guard | `tests/test_experts_qwen3.py::TestSteer::test_project_envelope_and_rebalance_preserve_output_and_balance_norms` |

## F-20 `llama.cpp` `qwen4exp` `expert_count != 256` corruption & LM Studio ROCm vs Vulkan speed trap

| | |
|---|---|
| Status | **Locked** (2026-12-15) |
| Symptom | (1) Appending a 257th or 258th routed expert (`qwen4exp.expert_count: 256 → 257/258`) produced corrupted output on both Vulkan and CPU (`-ngl 0`), even in an all-zero control test (`0` binary mismatches across all 911 original tensors). (2) Loading the new local GGUF in LM Studio ran at `28.8 tok/s` (`37k × 4` slots) vs Base's `68 tok/s` (`338k` ctx). |
| Cause | (1) `llama.cpp` 2.86.1's `qwen4exp` routing graph requires `expert_count = 256`. (2) LM Studio defaulted the newly added local model to its **ROCm** backend (`4` slots) while Base ran on **Vulkan** (`1` slot). |
| Fix | (a) Keep `expert_count = 256` 100% untouched and export via `mosv/gguf_qwen4_shexp.py` (`expert_shared_feed_forward_length: 512 → 768` in 8-bit `Q8_0`, `--shexp-gate-comp 1.0`, Shard 2 PLE hard-linked at `0` extra disk space). (b) Always select **Vulkan** (`Q4_0` KV + Flash Attention On) in LM Studio for `Qwen4-35B-A3B`. |
| Proof | Live `llama-server.exe` Vulkan test at `300k` context + `Q4_0` KV: `50–66 tok/s`, `17 * 23 = 391`, and a clean ~5,100-word 3-chapter novel arc in LM Studio with zero loops (`docs/RECIPE_QWEN4_35B_ENV8.md`). |
| Guard | `mosv/gguf_qwen4_shexp.py` (`shexp_gate_comp = 1.0` default) + `docs/RECIPE_QWEN4_35B_ENV8.md`. |
