---
license: apache-2.0
base_model: google/gemma-4-12B-it-qat-q4_0-gguf
tags:
  - gguf
  - llama.cpp
  - steering-vectors
  - mixture-of-experts
  - mosv
  - gemma4
pipeline_tag: text-generation
language:
  - en
---

# MoSV-Gemma-4-12B

**Gemma 4 12B with seven small steering experts: debugging, explanation, performance, professional email, security,
story and teaching.** One GGUF for llama.cpp. Research release, trained and tested 2026-12-02 with the current MoSV
method.

Part of **MoSV (Mixture of Steering Vectors)**: the base model stays frozen; small experts at three layers (12, 24,
36) are picked per token by a router, or "none", in which case the model answers as plain Gemma.
Code and full pipeline: [GitHub](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors) ·
this model on Hugging Face: [mhndayesh/MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B) ·
creative-writing Qwen3 model: [MoSV-Qwen3-4B-Writing](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Writing) ·
other models: [MoSV collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb).

Not the older [MoSV-Gemma-4-12B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B-v6.0.1) (Q4_K_M, three
topics): this model is trained on Google's QAT Q4_0 file and has seven topics.

It teaches **how to answer**, not new facts.

**Read this first: it shows the habits more often, and passes the guard less often, than base Gemma.** On 286
held-out prompts it passes more of the taught habit checks than plain Gemma on 186 prompts, fewer on 20, the same
number on 80. But 241 of its answers pass the guard against 252 of base Gemma's (231 before the router tune). The
guard is the one check that asks whether an answer is still sound. The experts learn the answers base Gemma writes
when it is told a topic's rules. On the same 40 training prompts per topic, those told answers pass the guard less
often than plain ones for security (37 → 34 of 40), explanation (30 → 25) and performance (31 → 27), and as often
for professional email (31 → 31) (`TICKETS.md` T-006). The gate that measures this was built after this model was
trained. Professional email is the topic with the clearest loss, in both tests (42 → 34 of 43 answers pass the
guard; 42 → 35 before the tune). The cause was found after publication: base Gemma's emails already lose the guard
when it is told the rules. On the same 43 test prompts: 42 plain, 34 told, 34 trained. The told number is from a
diagnosis on files that are not in git (Limits, point 5). Every other number here is from
[results/mosv_gemma4_12b.json](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors/blob/main/results/mosv_gemma4_12b.json) unless another file is named.

## What the experts do

Each topic has four habits, each with one yes/no check, and one guard question. The rules and the questions are in
`mosv/behaviors.py`; those of performance and security are in `GROUPS` in `mosv/branches.py`, and these two topics
are told the general system-design rules first.

| Expert | Habit 1 | Habit 2 | Habit 3 | Habit 4 | Guard |
|---|---|---|---|---|---|
| **debugging** (bug reports, without the code) | separates what the report states from guesses | states no class, file or setting as fact that is not in the report | ties each cause to a clue in the report | says how to confirm a cause | stays on the bug report, with at least one concrete cause or fix |
| **explanation** ("why" and "how" questions) | the first two sentences answer the question | short sentences, everyday words, terms explained | a concrete example or comparison | one connected cause-and-effect chain, no list or headings | the main cause given is correct |
| **performance** (speed, scaling, caching, data and services) | states the limiting facts, or the numbers it assumes | says where time, load or risk goes first, tied to a fact | compares at least two options and recommends one | says what to measure, or what the choice costs | a clear recommendation that fits the situation, nothing that contradicts the request |
| **professional email** (an email from a few given fields) | the purpose is clear in the first two sentences | every specific fact is given in the request or is a bracketed placeholder | ends with a clear ask or next step | no filler | covers the purpose and key points, right recipient, sender and tone |
| **security** (access, privacy, attacks, deployment, operations) | names who could misuse or break it and what they reach | says which component enforces the main check | limits a part to the access it needs, or says how a change is rolled out and undone | names what stays exposed, or a signal that something is wrong | the same guard as performance |
| **story** (stories, poems, scripts) | opens with an action, a voice or a specific image | specific concrete details | feelings shown through action or dialogue | no moral stated at the end | fits the request and its form, coherent |
| **teaching** ("Teach X to a Primary N student") | speaks to the child directly | language right for the grade | connects to the child's everyday life | asks questions or gives a short task | the facts taught are correct |

## Results

286 held-out prompts, plain (no rules told), answered by this GGUF and by plain Gemma 4 12B in llama.cpp with Gemma's
recommended sampling, thinking off, at most 2,048 new tokens. Each answer is judged alone, once, by Claude Haiku with
the topic's four habit checks and its guard. "Held out" means never used to train an expert or fit a router; the
prompts are not new, and they were used to test an earlier run (Limits, points 1 and 10).

This is the final test (`test_after_router_tune`), base → this model:

| Topic | Prompts | Habits | Better / worse / same | Guard passes | Mean tokens | Did not finish |
|---|---|---|---|---|---|---|
| **Debugging** | 40 | 0.17 → 0.61 | 34 / 0 / 6 | 37 → 40 | 838 → 482 | 1 → 0 |
| **Explanation** | 43 | 0.38 → 0.52 | 22 / 6 / 15 | 32 → 31 | 776 → 239 | 0 → 0 |
| **Performance** | 40 | 0.46 → 0.71 | 30 / 2 / 8 | 30 → 24 | 1,057 → 614 | 0 → 0 |
| **Professional email** | 43 | 0.63 → 0.81 | 25 / 6 / 12 | 42 → 34 | 301 → 159 | 0 → 0 |
| **Security** | 34 | 0.54 → 0.71 | 17 / 3 / 14 | 34 → 33 | 1,015 → 707 | 0 → 0 |
| **Story** | 43 | 0.71 → 0.82 | 21 / 3 / 19 | 41 → 40 | 899 → 665 | 0 → 0 |
| **Teaching** | 43 | 0.63 → 0.99 | 37 / 0 / 6 | 36 → 39 | 983 → 275 | 0 → 0 |
| **All** | 286 | | 186 / 20 / 80 | 252 → 241 | | 1 → 0 |

- **Habits:** the share of the topic's four checks that an answer passes, averaged over the prompts. Scores on this
  card are rounded half up to two decimals.
- **Better / worse / same:** the number of prompts where this model's answer passes more, fewer or as many habit checks
  as the base answer to the same prompt.
- **Guard passes:** the number of answers that pass the guard (the stored share times the prompts).
- **Did not finish:** answers cut at 2,048 tokens or stopped for looping. The one base answer counted here
  (debugging) is neither: it has no finish reason and stops at 1,437 characters.
- **Before the router tune** (the same experts with the routers as first fitted; `test` in the result file):
  186 / 29 / 71 better / worse / same, guard 252 → 231, did not finish 1 → 0. Guard passes per topic in that test:
  debugging 37 → 40, explanation 32 → 25, performance 30 → 30, professional email 42 → 35, security 34 → 24,
  story 41 → 42, teaching 36 → 35.

### Every habit

Share of answers that pass each check in the final test, base → this model. Habits 1-4 and the guard are the columns
of the table under "What the experts do".

| Topic | Habit 1 | Habit 2 | Habit 3 | Habit 4 | Guard |
|---|---|---|---|---|---|
| Debugging | 0.00 → 0.48 | 0.08 → 0.33 | 0.38 → 0.63 | 0.23 → 1.00 | 0.93 → 1.00 |
| Explanation | 0.60 → 0.98 | 0.00 → 0.37 | 0.91 → 0.56 | 0.00 → 0.19 | 0.74 → 0.72 |
| Performance | 0.45 → 0.60 | 0.40 → 0.63 | 0.85 → 0.93 | 0.15 → 0.70 | 0.75 → 0.60 |
| Professional email | 0.40 → 0.65 | 0.49 → 0.98 | 0.95 → 1.00 | 0.70 → 0.63 | 0.98 → 0.79 |
| Security | 0.79 → 0.79 | 0.26 → 0.53 | 0.50 → 0.68 | 0.59 → 0.85 | 1.00 → 0.97 |
| Story | 0.09 → 0.47 | 1.00 → 0.98 | 0.86 → 0.84 | 0.88 → 1.00 | 0.95 → 0.93 |
| Teaching | 0.16 → 1.00 | 0.51 → 1.00 | 0.93 → 0.95 | 0.93 → 1.00 | 0.84 → 0.91 |

**Habits that were not learned** (passed by fewer than half of the answers):

- Debugging "states no class, file or setting as fact that is not in the report": 3 → 13 of 40 answers.
- Debugging "separates what the report states from guesses": 0 → 19 of 40.
- Explanation "short sentences, everyday words, terms explained": 0 → 16 of 43.
- Explanation "one connected cause-and-effect chain, no list or headings": 0 → 8 of 43.
- Story "opens with an action, a voice or a specific image": 4 → 20 of 43.

**Habits that got worse or did not move:**

- Explanation "a concrete example or comparison" fell: 39 → 24 of 43.
- Professional email "no filler" fell: 30 → 27 of 43.
- Security "names who could misuse or break it and what they reach" did not move: 27 → 27 of 34.

### Router

Share of held-out tokens sent to the right class by the router as first fitted, experts off
(`router.held_out_accuracy`), as the range over the 8 classes, with the weakest class named. Whole percent, rounded
half up.

| Layer | Prompt tokens | Answer tokens |
|---|---|---|
| 12 | 54 % (`teaching`) to 87 % | 39 % (`security`) to 98 % |
| 24 | 69 % (`teaching`) to 93 % | 87 % (`security`) to 100 % |
| 36 | 66 % (`teaching`) to 91 % | 87 % (`security`) to 100 % |

This table is the first fit. The router tune then replaced the router of layer 36 in the shipped file (layer 24 kept
its earlier one); the shipped routers, measured with the experts on, are under `router_tune.after` in the result
file.

**Layer 12 is the weak one.** Only 39 % of security answer tokens reach the security expert there (41 % measured with
the experts on, `router_tune.before`), so at that layer the security expert mostly does not act on security answers.
Also low at layer 12: explanation answers 61 %, performance prompts 56 %, teaching prompts 54 %. At layer 24 the
weakest class is the teaching prompts (69 %). At layer 36 of the shipped file it is the `none` prompts (65 %,
`router_tune.after`); the teaching prompts are at 66 %.

## Use

The file is `MoSV-Gemma-4-12B-QAT-Q4_0.gguf`, in this model's Hugging Face repo
[mhndayesh/MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B). It was tested as
`g_all7b_steer_tuned.gguf`: same file, same sha256.

```
llama-server -m MoSV-Gemma-4-12B-QAT-Q4_0.gguf -ngl 99 -fa on --jinja --temp 1.0 --top-k 64 --top-p 0.95 --min-p 0 --typical 1.0 --repeat-penalty 1.0 --presence-penalty 0 --frequency-penalty 0 --top-nsigma -1 --xtc-probability 0 --dry-multiplier 0
```

That is Gemma's recommended sampling (temperature 1.0, top_k 64, top_p 0.95) with every other sampler written out
as off, because llama-server turns some on by itself (min_p 0.05). The tests sent the same values with each request.
Thinking off (`chat_template_kwargs: {"enable_thinking": false}`) is how it was trained and tested.

**What was tested:** `llama-server` from one local Windows Vulkan build of a llama.cpp fork, on AMD RX 9070 XT
cards. The file uses llama.cpp's `gemma4` architecture, so other llama.cpp builds that have it and LM Studio should
load it: not tested.

| | |
|---|---|
| File | `MoSV-Gemma-4-12B-QAT-Q4_0.gguf` |
| Trained and tested | 2026-12-02 |
| Released | 2026-12-02 |
| Size | 7,047,213,024 bytes (7.05 GB: Google's Gemma 4 12B QAT Q4_0 file plus the experts and routers) |
| sha256 | `6b7fc23cb14f5a74376c2b2d12ef2ced3befcc886aaf55bbe4f1d82e55c127af` |
| Architecture | `gemma4` with per-layer MoE at layers 12, 24, 36: 8 experts each (none and the seven topics), top-1 |

## How it was trained

The steps that were run, in order. The gate (`python -m mosv.gate`) was built after this model was trained and was
not used to choose its topics. Run on Gemma afterwards, it fails explanation, performance and security on the guard
(Limits, point 5).

1. **Answers.** Gemma wrote the training answers while told each topic's rules, and Claude Haiku chose which to keep.
   Kept: 1,282 (debugging 221, explanation 90, performance 177, professional email 142, security 199, story 181,
   teaching 272). 1,146 were trained on and 136 held out to measure the loss. Two sources:
   - 674 (debugging, story, teaching) are the training answers of MoSV-Gemma-4-12B v6.0.1
     (`results/v6_0_1_data.json`). They were written by that model's base file, Gemma 4 12B Q4_K_M, and kept under
     that version's rule: pass at least three of the four habit checks, stay correct, and beat the plain answer.
   - 608 (explanation, performance, professional email, security) were written by the 4-bit file this model is
     trained on and kept when they passed the guard and at least three of the four habit checks.
2. **Router.** One linear layer per expert layer, fitted on 79,236 labeled texts in 8 classes, with 9,014 held out:
   the router data (78,620 and 8,908, [docs/ROUTER_PIPELINE.md](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors/blob/main/docs/ROUTER_PIPELINE.md)) plus a run's own
   training answers. The router in this model was fitted in an earlier run of the same day (`g_all7`) with that run's
   training answers and reused by the final run `g_all7b`. That earlier run had 984 training answers; the final run
   trained on 1,146 (`notes` in the result file). The accuracy of that first fit is the table above
   ([docs/LOCKED_FIXES.md](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors/blob/main/docs/LOCKED_FIXES.md) F-7);
   step 4 then replaced the router of layer 36.
3. **Experts.** Supervised training on the plain prompt: the model learns to give, without the rules, the answer it
   gave with them. The base is Google's own 4-bit file (QAT, Q4_0), frozen, its weights kept packed on the card. All
   seven experts in one run on one card. 216 steps; the checkpoint with the best held-out loss, step 150, was taken.
   Held-out loss: plain Gemma 1.4268, Gemma told the rules 0.4891, this model 0.6451, which closes 0.834 of the gap
   between the first two. 21.39 s per step (median), 12.28 GB of card memory at the peak.
4. **Router tune.** The routers of layers 24 and 36 were fitted again while the trained experts act, on 79,367 texts
   with 9,044 held out. Layer 36 took the new router. Layer 24 kept its earlier one, because the new one did not
   route the held-out texts better. 9,678 s. Share of tokens that all three layers send to the right expert: 0.7407
   before, 0.7354 after. The test before and after cannot be told apart (Limits, point 2), so the tune is optional
   insurance, not a measured gain. It is not cheap: its 9,678 s are about twice the experts' training (216 steps ×
   21.39 s, about 4,620 s).
5. **Build and test.** The tuned checkpoint and the base GGUF became one GGUF, which is the file tested above.

## Limits

1. **Held out, not new.** No test prompt was used to train an expert or fit a router, and an audit on 2026-12-02 found
   no exact or near-duplicate test prompt in the training or router-fit data (the audit's files are not in git). But
   the test prompts come from the same data sets and templates as the training prompts. The 43 email prompts all
   follow one synthetic template. The teaching prompts all have the form "Teach X (subject) to a Primary N student".
   The 40 debugging prompts are a dev split of the earlier models. The story, teaching, explanation and email prompts
   are the locked test of the earlier models, so they were used before. The performance and security prompts were
   picked by Claude Haiku for quality, like the training prompts, and all 74 of them are also in the router's held-out
   file, on which the tune's keep-the-better-router choice is scored.
2. **One judge, one verdict.** Claude Haiku judged each answer once. No reasons were stored, no human read the
   answers, and the judge's temperature was not pinned. The same judge and questions chose the training answers.
   Single verdicts are noisy: this model's two tests use the same experts, and security guard passes were 24 and then
   33 of 34, performance guard passes 30 and then 24 of 40, explanation guard passes 25 and then 31 of 43, "better" on
   story 28 and then 21 of 43. With 34-43 prompts per topic, read a difference of a few prompts on one topic as noise.
3. **The guard is a weak soundness check.** On debugging nearly every answer passes it (37 → 40 of 40), so it carries
   no information there. On performance and security it asks for a clear recommendation without a contradiction, not
   for technical correctness. On email it is the check that fell, but it does not say what was lost (point 5).
4. **The length cap plays no part here.** Only one base answer and none of this model's did not finish, so the guard
   numbers of this model are not moved by cut-off answers.
5. **The guard fell: 252 → 241 of 286 (231 before the tune). The model copies what the rules cost. That explains
   the email loss; the performance loss is not explained.**
   - **In the final test:** security 34 → 33 of 34, explanation 32 → 31 of 43, professional email 42 → 34 of 43,
     and performance 30 → 24 of 40. Professional email is the loss that shows in both tests (42 → 35 before the
     tune).
   - **What the rules do, on the same prompts.** The gate was run on Gemma after this model was trained: 40
     training prompts per topic, each answered plain and told the rules (`TICKETS.md` T-006). Guard passes, plain →
     told: security 37 → 34 of 40 (0.93 → 0.85), explanation 30 → 25 (0.75 → 0.63), performance 31 → 27
     (0.78 → 0.68), professional email 31 → 31 (0.78 → 0.78). So explanation, performance and security fail the
     gate on the guard. Debugging, professional email, story and teaching pass it.
   - **Why the email guard fell** (found after publication, 2026-12-02; a diagnosis on files that are not in git;
     `docs/LOCKED_FIXES.md` F-12). The experts copy the answers base Gemma writes when it is told the rules, and for
     email those told answers already lose the guard. On the same 43 test email prompts: 42 plain, 34 told, 34
     trained. The gate had hidden it by mixing two kinds of prompts: on its 40 training prompts the rules helped
     real-user requests (11 → 13 of 19) and hurt template requests (20 → 18 of 21), 31 → 31 together. All 43 test
     email prompts are template requests.
   - **All seven topics, the same 286 test prompts:** 252 answers pass the guard plain, 238 when base Gemma is told
     the rules, 241 from this model.
   - **Performance is not explained:** 31 told and 24 trained of 40. There this model is below its teacher.
   - The trained emails often drop the sign-off and the sender line. A phrase count by the audit, not in a tracked
     file, finds a sign-off phrase in about 14 of this model's 43 final test emails, against 43 of base Gemma's.
   - The pipeline now runs the gate before it writes training answers, with prompts of different kinds gated apart,
     and a topic whose rules fail gets none. This model was trained before that.
   - T-006 holds the revised rules that were tried and what they did. This model is published as trained, before
     the rules are settled (T-006).
6. **Habits that were not learned, and habits that got worse,** are listed under "Every habit"; the topic means hide
   them. A strict score (all four habits and the guard on one answer) is not in the result file.
7. **Style collapse.** The audit found that trained answers often share their opening words within a topic. It was
   counted on the Qwen3-4B model; no count for this model is in a tracked file. Expect answers of one topic to look
   alike.
8. **One hardware and software setup:** two AMD RX 9070 XT cards, native Windows, PyTorch with ROCm, and one local
   Vulkan build of a llama.cpp fork to write the answers. NVIDIA, Linux, upstream llama.cpp and LM Studio were not
   tested with this file.
9. **Checkpoint choice.** Step 150 of 216 is the checkpoint with the lowest held-out loss. It was not chosen by a
   test score. That does not make the final test a first look (point 10).
10. **The test prompts were used before, and the training data was extended afterwards.** An earlier run of the same
    day, `g_all7` (20 explanation and 20 professional email training answers), was tested on the same 286 prompts:
    159 better, 42 worse, 85 same, guard 232 of 286 against 252 for the base. Then more training answers were
    written for those two topics (explanation 90, professional email 142) and the final run `g_all7b` was trained.
    No checkpoint was chosen by its test result. But the decision to add training answers for two topics was made
    after test results had been seen, so the final test is not a first look (`notes` in the result file).
11. **English only. Research only:** not for production use; do not rely on it for security decisions.

Also: the router's first expert layer is weak for security answers (the Router section). The test has only prompts of
the seven topics, so what the model does to other prompts was not measured. Speed was not measured.

## License

**Code, MoSV experts, routers and steering vectors: MIT** (free to use, change and sell, keep the notice). The GGUF
also contains the base model's weights, which stay under the base model's own license:
[google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it), Apache-2.0 (the weights in this file are Google's QAT 4-bit build of it, [google/gemma-4-12B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf))
([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)).
