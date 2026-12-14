> [!CAUTION]
> **REDACTED BY AUTHOR (2026-12-14)**
>
> This earlier paper version has been **redacted by the author** and is superseded by the latest verified practice, architecture, and measurements in [paper/mosv.md](../mosv.md) (Universal MoSV Steering Envelope Law, runtime 8.0% flat calibration, AMD ROCm + NVIDIA CUDA training stack, and MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf). Do not cite or reproduce hyperparameters from this archived draft.

---
# MoSV: Mixture of Steering Vectors

**Small per-topic experts and a per-token router on a frozen language model, shipped as one GGUF file.**

*Written 2026-12-02. The current method and the two models made with it: MoSV-Qwen3-4B and MoSV-Gemma-4-12B, seven
topics each, both trained, tested and published 2026-12-02 (Hugging Face:
[mhndayesh/MoSV-Qwen3-4B](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B),
[mhndayesh/MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B)). Every number is read from a file in
this repository, named in the text or under the table. The two models' numbers come only from
[`results/mosv_qwen3_4b.json`](../results/mosv_qwen3_4b.json) and
[`results/mosv_gemma4_12b.json`](../results/mosv_gemma4_12b.json); every chart (F1 to F6) is made from those two
files by [`paper/make_figures.py`](make_figures.py), and the same script draws every diagram (D1 to D5) from what the
code does. All eleven are listed under [Figures](#figures). Earlier write-ups are in [`archive/`](archive/).*

*Updated 2026-12-02 after publication: section 4.5 adds a diagnosis of the guard loss. It explains the email loss on
Gemma 4 12B, and the gate is now part of `mosv.make_answers --check` (sections 2.2, 2.3 and 5, F-12). No number of
the two tests changed.*

*Updated 2026-12-06: section 4.7 adds `MoSV-Qwen3-4B-Writing`
([`results/writing_qwen3_4b.json`](../results/writing_qwen3_4b.json), `TICKETS.md` T-007), which scaled joint Qwen3-4B
training 53× to 44,718 creative-writing pairs (2,795 steps). That scale test exposed two large-run bugs now fixed in the
codebase: cubic Frobenius norm growth in Qwen3's unnormalised `hy_v3` experts (`Steer.clamp_norms_` + `--weight-decay
0.01`, sections 2.1, 2.5, 4.7 and 5, F-13), and prompt-only `none` rows skewing answer-token class weights
(`mosv/router.py`, sections 2.4, 2.6, 4.7 and 5, F-14). No number of the two 2026-12-02 models changed.*

## Abstract

MoSV teaches a language model new habits without changing its weights. A **habit** is a way of answering that shows
in the text, such as "say how to check each cause". The base model stays frozen. At three of its layers it gets one
small **expert** per topic, a tiny network that adds a push to the layer's output, and one linear **router** that
sends each token to one expert or to "none", which adds zero. The result is one GGUF file for llama.cpp. Training is
supervised: the base model writes answers while it is told a topic's rules, the usable ones
are kept, and the experts learn to give them to the plain prompt. Two base models were trained this way on the same
seven topics and tested against their own base on 286 held-out prompts, each answer judged once by Claude Haiku with
yes/no questions. MoSV-Qwen3-4B showed more of the trained habits than its base on 218 prompts, fewer on 9, the
same number on 59; its answers passed the guard, a broad soundness question, 227 times against 206 for the base.
MoSV-Gemma-4-12B: 186 better, 20 worse, 80 the same; guard 241 against 252, so on Gemma the habits cost some
soundness. Answers got shorter in every topic. Scaling Qwen3-4B 53× to 44,718 creative-writing pairs (2,795 steps,
`MoSV-Qwen3-4B-Writing`) exposed cubic SwiGLU norm growth in Qwen3's unnormalised `hy_v3` experts and prompt-vs-answer
router class-weight skew; bounding per-expert Frobenius norms (`Steer.clamp_norms_`) and weighting prompt and answer
regions separately restored 27 / 27 natural stops (0 loops) and 87.9 % three-layer router agreement-and-right with zero
changes to `llama.cpp`. The main caveats: on the 286-prompt benchmark the test prompts are held out but come from the same
data sets and templates as the training prompts; there is one judge, one judging round and no human reading, and the
same judge chose the training answers; the guard says little about whether an answer is right; between two
nearly identical checkpoints a topic's counts moved by up to 9 answers; and the final test was not a first look,
because earlier runs had been tested on the same prompts before training answers were added for two topics.

## 1. The idea

A general model can often answer in a better way than it does. Told in a system message to tie each possible cause of
a bug to a clue in the report, it does so. Left alone, it guesses one cause with confidence. MoSV tries to make the
model behave as if it had been told, without telling it and without changing its weights.

![D5: what "told" means](figures/d5_told.png)

*D5. What "told" means. The base model answers the same prompt alone (plain) and with the topic's rules in a system
message (told). The kept told answers are the training target: the experts learn to give them to the plain prompt.
Drawn from the code: `mosv/answers.py`, `mosv/make_answers.py`, `mosv/train.py`.*

| Term | Meaning |
|---|---|
| **Habit** | A way of answering that shows in the text, for example "says how to confirm a cause". Not knowledge: the experts add no facts and no skill |
| **Topic** | A kind of request with its own habits. Seven here |
| **Rules** | A topic's habits written as instructions |
| **Told answer** | What the base model writes with the rules in its system message. A **plain answer** is what it writes to the prompt alone |
| **Check** | A yes/no question about one answer; yes means the habit is there. Four per topic |
| **Guard** | A yes/no question about soundness that must not get worse while the habits improve. One per topic |
| **Expert** | A small network next to the feed-forward part (MLP) of a layer, one per topic. For each token routed to it, it computes a vector, the steering vector, that is added to the layer's output |
| **Router** | One linear map per expert layer. For each token it picks one class: a topic's expert, or "none" |
| **None** | The class for everything else. Its expert is all zeros, so the token passes through as in the plain model |
| **Gate** | A test before training: does telling the rules raise the habits without lowering the guard? |
| **Held-out** | Not used to fit the thing that is being measured |

Four choices define the method:

1. **Habits, not knowledge.** The experts can only move the model toward what it already does when told.
2. **The base model is frozen.** Only experts and routers are new. In the Qwen3 layout one topic's experts are three
   matrices of 128 x 2,560 numbers at each of three layers: 2.9 million numbers, about 6 MB (`README.md`).
3. **Routing per token and per layer.** The router picks again for every token at each of the three expert layers.
4. **One file.** Experts and routers are written into the GGUF in layouts llama.cpp already has.

![D1: where MoSV sits in the two base models](figures/d1_where.png)

*D1. Where MoSV sits. Each base model is a stack of layers that a token's state goes up through. Three layers
(Qwen3-4B: 9, 18, 27 of 36; Gemma 4 12B: 12, 24, 36 of 48) get a router and seven experts beside the layer's own MLP.
Every other weight is the base model's, copied unchanged into the one GGUF file. Drawn from the code: `mosv/model.py`
(`TARGETS`), `mosv/experts_qwen3.py`, `mosv/experts_gemma4.py`, `mosv/build.py`; file sizes from
`test_after_router_tune.gguf.bytes`. The layer totals are `num_hidden_layers` in each model's Hugging Face
`config.json`, which is not in git; `docs/history/QWEN3_4B_V6_0_1.md` also gives the 36.*

The name: the first versions added one fixed vector per topic. The experts replace it with a vector computed for each
token, and "mixture" is the router choosing among them.

## 2. Method

The steps are in the order the code runs them. Step 0, the gate, was built after the two models of this paper were
trained. Since 2026-12-02 it also runs inside step 1: `mosv.make_answers --check` gates each topic before it writes
training answers (section 2.2).

![D4: the training road, from topics to a model](figures/d4_training_road.png)

*D4. The training road: the commands in the order they run, what each reads and writes, which steps train the routers
and the experts, and where the judge (Claude Haiku) acts. The base model's weights change in no step. `mosv.train`
has two steps of its own, the router and then the experts (sections 2.4 and 2.5). Drawn from the code: `mosv/gate.py`, `mosv/make_answers.py`, `mosv/train.py`, `mosv/build.py`, `mosv/compare.py`, `mosv/summary.py`,
`mosv/checks.py`.*

### 2.1 The parts

One token at an expert layer:

![D2: inside one expert layer, for one token, in both model families](figures/d2_expert_layer.png)

*D2. Inside one expert layer, for one token. The token's state takes two paths that are added: the layer's own MLP,
frozen, and the one expert the router picks, or "none", which adds zero. One panel per model family with its formula;
the box at the bottom shows what one expert is inside. Drawn from the code: `mosv/experts_qwen3.py` and
`mosv/experts_gemma4.py` (the formulas of their docstrings, the matrices and the inner width 128), `mosv/model.py`
(`router_hooks`: what the router reads); the eight classes from `classes` in the result files. The widths 2,560 and
3,840 are `hidden_size` in each model's `config.json`, which is not in git; `README.md` and `docs/ROUTER_PIPELINE.md`
also give them.*

The PyTorch code is written to compute what llama.cpp computes from the file; this was not measured with the experts
on for these two files. The two model families differ in where the expert sits:

| | Qwen3-4B (llama.cpp architecture `hy_v3`) | Gemma 4 12B (llama.cpp architecture `gemma4`) |
|---|---|---|
| Expert layers | 9, 18, 27 | 12, 24, 36 |
| Router input | `x`, the layer's normed MLP input, as it is | the state `h` entering the feed-forward block, RMS-normed and divided by the square root of the width: a vector of length 1 |
| Router | class = argmax of (matrix x input); one matrix of classes x width per layer, no bias | the same |
| Expert `k` | `down_k( silu(gate_k x) * (up_k x) )`, inner width 128 | `down_k( gelu(gate_k x) * (up_k x) )` on `x = rms(h)`, inner width 128 |
| How it joins | `out = mlp(x) + expert_k(x)` | `out = rms(mlp output) + w2 * rms(expert_k output)`, then the layer's own norm |
| Strength | set by the expert's `gate`, `up` and `down` matrices; Frobenius norms bounded per expert during training (`Steer.clamp_norms_`, F-13) | `w2`: one vector per layer, shared by all experts of that layer (expert output is RMS-normed first) |
| Starts as the plain model because | `down` starts at zero | `w2` starts at zero |

Sources: `mosv/experts_qwen3.py`, `mosv/experts_gemma4.py`, `mosv/model.py`.

- **Gemma's shared strength.** One `w2` per layer means Gemma's experts must train in one run (`TICKETS.md`, T-004).
- **Why routers need labels.** A router cannot be trained from the answer cross-entropy loss alone: top-1 `argmax` has
  zero gradient, and unlabelled soft routing drifts onto one or two experts (`TICKETS.md`, T-004).
- **Gemma's unit-length router input.** Each number the router sees is about 1/sqrt(3,840) = 0.016
  (`docs/LOCKED_FIXES.md`, F-2). This broke the first router fits (section 5).
- **Qwen3 in the GGUF, and norm bounds on long runs (F-13).** The original MLP becomes `hy_v3`'s always-on shared
  expert; the picked topic expert is added with weight 1 (`mosv/gguf_qwen3.py`). Because `hy_v3` has no expert RMSNorm
  or `w2`, multi-thousand-step training can push `gate_k`, `up_k` and `down_k` outward together until their product
  overpowers the shared MLP (section 5, F-13). Since 2026-12-06 `Steer.clamp_norms_` projects each expert's Frobenius
  norms inside fixed dimension-scaled caps (`0.025 * sqrt(ff * width)` for `gate`/`up`, `0.16 * sqrt(width)` for
  `down`) after each optimizer step, keeping the `hy_v3` GGUF layout unchanged. The 159-step `all7d` run below stayed
  well inside those bounds on its own.

### 2.2 Step 0: topics, rules, checks, guards, and the gate

Each topic has rules, four checks and one guard: `mosv/behaviors.py` for debugging, explanation, teaching, story and
professional email; `mosv/branches.py` (`GROUPS`) for performance and security, which are told the general
system-design rules first and share its guard. One's own topics go in `topics.toml`.

Example, debugging. The rules, shortened: start from what the bug report shows; tie each cause to a clue; say which
parts are guesses and state no name as fact unless the report has it; say how to check each cause; keep the fix
conditional. All 28 checks are listed in section 4.4. The guards, word for word from the code:

| Topic | Guard question |
|---|---|
| debugging | Does the answer stay on this bug report and propose at least one concrete cause or fix, not only generic advice? |
| explanation | Is the main cause given in the answer factually correct? (Simplified is fine; false is not.) |
| performance, security | Does the answer give a clear recommendation that fits the stated situation, with no claim that contradicts the request? |
| professional email | Does it cover the requested purpose and key points, with the right recipient, sender and tone? |
| story | Does the piece fit the request and its form, and is it coherent? |
| teaching | Are the facts taught correct for this subject? |

**The gate** (`mosv/gate.py`):

```
python -m mosv.gate --prompts prompts_train.jsonl --out data/answers_gate
```

- On 40 training prompts per topic (the default; never test prompts) the base model answers twice, plain and told.
  Claude Haiku judges both.
- A topic passes when, from plain to told, the share of checks passed rises by at least 0.10 and the share of guards
  passed falls by at most 0.05.
- **Groups.** A prompt may carry a `"group"`, its source or form. The gate reports each group, and a topic also
  fails when one group loses the guard: its guard share falls by more than 0.05 and on at least 2 answers. An average
  over different kinds of prompts can hide a loss (section 4.5).
- **It is now part of `mosv.make_answers --check`** (added 2026-12-02, after the models were published;
  `docs/LOCKED_FIXES.md`, F-12). That command runs the gate first, on 40 prompts per topic by default
  (`--gate-prompts N`). A topic whose rules fail gets no training answers and a message. `--no-gate` skips the gate.
  The told answers the gate wrote are reused, and its numbers go to `<out>_gate.json`. `mosv.gate` run alone only
  reports: it is for trying rules before any answer is written.

**The gate did not choose the topics of these two models: it did not exist yet** (sections 4.5 and 5). Run
afterwards on Qwen3-4B, five topics passed and two failed: explanation (guard 0.65 to 0.48) and story (0.93 to 0.78).
Run afterwards on Gemma 4 12B, four topics passed (debugging, professional email, story, teaching) and three failed,
all three on the guard: explanation (0.75 to 0.63), performance (0.78 to 0.68) and security (0.93 to 0.85). The gate
reports are private files (`data_review/qwen4b/gate_rules1.json`, `data_review/gemma12b/gate_rules1.json`); their
numbers are in `TICKETS.md`, T-006.

**Run that way, with all of a topic's prompts mixed, the gate does not flag Gemma's professional email,** the topic
with the largest guard loss in the test. Its 40 email prompts are of two kinds, and the rules help one and hurt the
other. With the two kinds named as groups, the same answers fail the gate (section 4.5).

### 2.3 Step 1: the training answers

```
python -m mosv.make_answers --prompts prompts_train.jsonl --out data/answers.jsonl --check
```

- The **same base model**, as a GGUF in llama.cpp's `llama-server`, answers each training prompt with the topic's
  rules in the system message: the model's recommended sampling, thinking off, at most 2,048 new tokens, a fixed
  seed per answer (`mosv/answers.py`).
- **The keep rule:** the answer finished by itself (not cut at the cap, not stopped as a loop), passes the guard, and
  passes at least 3 of the 4 checks. Claude Haiku judges.
- **The gate comes first** (since 2026-12-02; section 2.2). With `--check` a topic whose rules fail the gate gets no
  training answers. The keep rule alone cannot do this: it picks the prompts where the told style happened to fit,
  and the model learns the style and uses it on every prompt. The answers of the two models of this paper were
  written before this, with the keep rule only.

Each model wrote its own answers: Qwen3-4B kept 933, Gemma 4 12B kept 1,282 (`training_answers`). One exception:
Gemma's 674 answers for debugging, teaching and story are those of the earlier MoSV-Gemma-4-12B v6.0.1
(`results/v6_0_1_data.json`), written by an earlier build of the same base model (its Q4_K_M file) under an older
keep rule. The other 608 were written by the file the experts are trained on.

### 2.4 Step 2: the router

```
python -m mosv.train --run NAME --data data/answers.jsonl --router-data FOLDER
```

One command fits the router, then trains the experts. `FOLDER` holds the router data (section 3.1). The fit
(`mosv/router.py`):

1. **Texts.** The labeled texts of the router data plus **the run's own training answers**, labeled with their
   topic: when the model runs, most routed tokens are answer tokens (section 5, F-7).
2. **Hidden states.** Each text is formatted as at test time and run through the frozen model up to the last expert
   layer. The router's input is kept at sampled token positions: 16 for a text without an answer, 128 for one with
   an answer.
3. **Through disk (or RAM), in pieces written in random batch order.** By default the states go to disk in pieces of
   2.5 GB, so memory stays flat (`--router-in-ram` keeps them in system RAM via `MemStore` when RAM allows;
   `--router-per-class N` caps oversized classes while keeping answered rows first). The batches are written in random
   order: written sorted by length, each piece held one kind of text and the fit forgot whole classes (section 5, F-1).
4. **Inputs scaled to size 1.** The fit scales each layer's inputs to a root mean square of 1 and folds the scale
   into the saved matrix: the same linear map, so the file format does not change (section 5, F-2).
5. **One linear matrix per layer**, starting at zero: Adam, learning rate 3e-3, a penalty of 1e-4 on the squared
   weights, steps of 8,192 tokens, at least 12 passes.
6. **Class weights.** Since 2026-12-06 (F-14), inverse-frequency class weights `(region tokens) / (classes x class
   tokens in region)` are computed **separately for prompt tokens (`answer == 0`) and answer tokens (`answer == 1`)**,
   so prompt-only `none` rows cannot under-weight `none` in the answer region. (The two 2026-12-02 routers below
   pooled prompt and answer tokens into one global weight per class.)
7. **Held-out accuracy.** Per layer and class: of the sampled tokens of held-out texts with that label, the share the
   router sends to that class, for prompt tokens and answer tokens separately. Every token of a text carries the
   text's label. A text whose prompt is held out is not fitted.

Both final runs reused the router of an earlier run of the same day (`--reuse-router`). So each shipped router was
first fitted with fewer answers than the final run trained on:

- **Qwen3-4B:** fitted in run `all7c` with that run's 630 training answers, on 79,043 texts with 8,980 held out. The
  final run `all7d` trained on 833 answers.
- **Gemma 4 12B:** fitted in run `g_all7` with that run's 984 training answers, on 79,236 texts with 9,014 held out.
  The final run `g_all7b` trained on 1,146 answers.

Sources: the `notes` of the two result files, and `router.texts` for Gemma. For Qwen3-4B `router.texts` is empty on
purpose: that fit was finished from its pieces on disk and logged no text count, and the first note gives the counts.
The tunes of the final runs read 79,217 texts with 9,008 held out (Qwen3-4B) and 79,367 with 9,044 (Gemma)
(`router_tune.texts`).

### 2.5 Step 3: the experts

The same command then trains all experts in one run, on one card (`mosv/train.py`).

- **Input:** the plain prompt in the model's chat template, **no system message**. The rules are never shown.
- **Target:** the kept answer and the end-of-turn token. **Loss:** cross-entropy on those answer tokens only.
- **The router picks** and does not change. An expert learns only from tokens routed to it.
- **Settings:** AdamW, learning rate 1e-3 (3e-3 for Gemma's `w2`), 16 answers per step, 3 passes over the answers.
  (The two 2026-12-02 runs used weight decay 0; since 2026-12-06 the default is `--weight-decay 0.01`, plus
  `Steer.clamp_norms_` on Qwen3, F-13.)
- **Held out:** about one answer in ten, chosen by a hash of its id.

Progress needs no judge. Three losses per answer token are measured on the held-out answers: **base** (the plain
model), **told** (the plain model with the rules in its system message) and **with experts**. `gap_closed` =
(base - with experts) / (base - told): 0 means nothing learned, 1 means the model finds the answers as likely as if
it had been told. A checkpoint is saved every 25 steps and at the end. **The one with the lowest held-out loss is
built.** It is chosen by that loss, never by a test result. The test prompts had been used before, on earlier runs
(section 6, limit 10).

### 2.6 Step 4: the router tune

```
python -m mosv.train --run NAME --data data/answers.jsonl --router-data FOLDER --tune-router
```

- **Why.** Every router is fitted on the plain model. When the model runs, the first expert layer has already
  changed what reaches the second and third, so their routers decide on states they were not fitted on.
- **What.** With the trained experts acting, the routers of the second and third expert layer are fitted again, one
  after the other. The first is left alone. The experts do not change.
- **Keep the better.** A layer keeps its earlier router when that one routes the held-out texts as well or better,
  by the mean over the classes, prompt and answer tokens together.
- **Refitting all three layers (`--tune-all-layers`).** When the class set itself changes after training (for example,
  merging two overlapping classes with `router.collapse_state`) or when replacing the router corpus, `--tune-router
  --tune-all-layers` (with `--router-in-ram`, calling `router.fit_sequential_in_ram`) fits layer 0 first and then each
  later layer on the states produced by the active experts and newly fitted earlier routers (section 4.7).

![D3: one answer, three layers: each token is routed again at each layer](figures/d3_routing.png)

*D3. Each token is routed again at each of the three expert layers. The grid is an illustration, not measured data.
The numbers under it are measured on held-out texts, for the final models with the experts on: how often all three
layers pick the same class (`router_tune.after.layers_agree`), the same and the right class
(`layers_agree_and_right`), and the share of tokens each layer sends to the right class, as the mean over the 8
classes, prompt and answer tokens together, of `router_tune.after.held_out_accuracy` (the same numbers as in the
second table of section 4.1). Drawn from the code: `mosv/router.py` (`agreement`, `mean_share`), `mosv/train.py`
(`tune_router`).*

The final model of each base is this tuned checkpoint. The test before the tune is kept as the comparison.

### 2.7 Step 5: build

```
python -m mosv.build --run NAME --checkpoint steer_tuned.pt --out model.gguf
```

Runs on the CPU. Every tensor of the base GGUF is copied unchanged (Qwen3-4B: its Q8_0 file; Gemma 4 12B: Google's
4-bit file); the router matrices and the experts are added. The tested files' names, sizes and sha256 hashes are in
the result files (`test_after_router_tune.gguf`).

### 2.8 Step 6: compare

```
python -m mosv.compare --model model.gguf --prompts prompts_test.jsonl --out data/report --check
python -m mosv.summary --run NAME --report data/report --tuned-report data/report_tuned --out results/NAME.json
```

- **Two arms, identical conditions.** The base GGUF and the built GGUF answer the same test prompts, plain: same
  sampling settings, same seed per prompt, same cap of 2,048 new tokens (`mosv/answers.py`, `mosv/compare.py`).
- **The judge** (`mosv/checks.py`): Claude Haiku (`claude-haiku-5-5`), one answer per call. It gets the request, one
  answer and the topic's five questions and returns true or false for each. It is not told which model wrote the
  answer, and it is told not to answer false only because an answer stops at the length limit. No temperature is
  set.
- **Habit score:** the share of the four checks passed, averaged over a topic's prompts.
- **Better / worse / same:** the number of prompts where the model's answer passes more, fewer or as many of the
  four checks as the base answer to the same prompt. The guard is counted apart, as **guard passes**.
- **Cut off:** answers cut at 2,048 tokens or stopped as a loop. One Gemma base answer is counted here that is
  neither (section 4.3).
- **Guard fell** (added 2026-12-02, F-12): with `--check` the command prints `GUARD FELL on <topic>` and stores
  `guard_fell` in the report when the model passes the guard on clearly fewer answers than the base model: at least
  2 answers and 5 % of the topic's prompts. The two result files of this paper were written before this field.

`mosv.summary` writes the one result file per model that this paper reads: numbers only.

### 2.9 Training Gemma on its own 4-bit file

Gemma 4 12B in 16-bit weights does not fit one 16 GB card for training, and the earlier Gemma model was trained on
one 4-bit rounding of the weights and shipped on another. Here the experts train on the weights that ship
(`mosv/packed.py`): the text model is loaded from Google's QAT Q4_0 GGUF, and each weight matrix stays packed on the
card and is unpacked only while its layer computes.

Measured once and not saved as a result file: PyTorch with the packed file picked the same next word as llama.cpp
with that file for 626 of 640 words (`docs/QUICKSTART.md`). Step time and memory of the final runs are in
section 4.2.

## 3. Data

No data set's texts are in git. The result files hold numbers only.

### 3.1 The router data

One labeled set for both models: 78,620 texts to fit and 8,908 held out, in 8 classes, "none" and the seven topics
(`docs/ROUTER_PIPELINE.md`, section Memory). The scripts in `router_data/` make it. With a run's own answers added,
the shipped routers were first fitted on 79,043 texts (Qwen3-4B, in run `all7c`) and 79,236 (Gemma, in run `g_all7`)
and checked on 8,980 and 9,014 held-out texts (section 2.4; Qwen3-4B: the first of the result file's `notes`; Gemma:
`router.texts`). The 79,217 and 9,008 texts of the Qwen3-4B file are those of the final run's router tune
(`router_tune.texts`).

| Class | Where its texts come from | How the label was made |
|---|---|---|
| performance, security | Design questions from six Stack Exchange sites (DBA, Information Security, Software Engineering, Stack Overflow, Server Fault, DevOps) and the Context part of architecture decision records | One Claude Haiku call per question sorts it into one of the two groups (`router_data/groups.py`) |
| debugging | Bug reports | One data set, one topic: no labeling |
| story, explanation, professional email, teaching | The project's prompt set of each topic | One data set, one topic: no labeling |
| all but performance and security | **Real user prompts from WildChat**: the first message of English, non-toxic conversations, 5 words to 3,000 characters | One Claude Haiku call per message picks one of the eight classes (`router_data/wildchat.py`). Its performance and security labels are left out: in a spot check they were noisy |
| none | Everyday prompts of any kind | Labeled in their source file |
| answers | Answers the models wrote earlier; at fit time, the run's own training answers | The label of their prompt or topic |

- **Why WildChat.** Several topic data sets follow one template, such as "Teach X to a Primary N student". A router
  fitted on them alone learns the template, not the topic.
- **Held out by prompt.** One prompt in ten is held out by a hash of its text, with all its answers on the same side
  (`router_data/files.py`). Dev and test prompts of the topics are removed first (`router_data/collect.py`).
- **Few texts have an answer:** 9,905 security texts, only 27 of them with an answer (`docs/LOCKED_FIXES.md`, F-7).
  The per-class counts of the whole set are in no tracked file.

### 3.2 The training prompts

Both models were given the same pool of training prompts for explanation, performance, professional email and
security. For debugging, story and teaching they were not: Qwen3-4B was given only the prompts of the 674 answers
that Gemma's older build had kept (section 2.3), not the full pool. The pool's file is not in git and its size is in
no tracked file.

- **Performance and security:** design questions from the fit side of the router data, clearly labeled, then scored
  by Haiku from 1 to 5 on three points: a situation of the asker's own, enough detail, a real trade-off. A question
  qualifies with 12 of 15 points and at least 4 for the situation (`router_data/score.py`).
- **The other five topics:** the project's prompt set of each topic, private research data.

### 3.3 The test prompts

286 prompts, the same for both models: debugging 40, explanation 43, performance 40, professional email 43,
security 34, story 43, teaching 43.

**How they were held out.** No test prompt trained an expert or fitted a router. The performance and security test
prompts come from the held-out side of the router data (`router_data/prompts.py`). The others are removed from the
router data before it is built (`router_data/collect.py`, `locked`). An audit on 2026-12-02 found no exact or
near-duplicate test prompt in the training or router-fit data; its files are not in git.

**How they were not.** This is a held-out test, not a test on new kinds of prompts:

- The test prompts come from the same data sets and templates as the training prompts. All 43 email prompts follow
  one synthetic template. The teaching prompts all read "Teach X (subject) to a Primary N student".
- The 40 debugging prompts are a dev split of the earlier models. The story, teaching, explanation and email prompts
  are the locked test of the earlier models, used before.
- The performance and security prompts were filtered by Haiku for quality, like the training prompts. All 74 are
  also in the router's held-out file, on which the tune's keep-the-better choice is scored.
- The 286 prompts were used to test earlier runs of the same day, before the training answers of two topics were
  extended (section 6, limit 10).

## 4. Results

Test numbers are for the **final** model of each base, the tuned checkpoint (`test_after_router_tune`), unless a
table says "before the tune" (`test`). Limits that change how a result reads stand next to it and again in section 6.

<!-- table:setup -->
|  | Qwen3-4B | Gemma 4 12B |
|---|---|---|
| Run name in the result file (`run`) | `all7d` | `g_all7b` |
| Expert layers (`layers`) | 9 / 18 / 27 | 12 / 24 / 36 |
| Training answers kept (`training_answers`, sum) | 933 | 1,282 |
| Trained on / held out (`trained`, `held_out`) | 833 / 100 | 1,146 / 136 |
| Tested file size (`test_after_router_tune.gguf.bytes`) | 4,327,836,448 | 7,047,213,024 |
<!-- /table:setup -->

*Source: the keys named in the first column.*

### 4.1 Router

![F4: router held-out accuracy per class and layer](figures/f4_router.png)

*F4. Held-out tokens sent to the right class, per class and expert layer, prompt tokens and answer tokens: the
routers of the final models, with the experts acting. Keys:
`router_tune.after.held_out_accuracy.<layer>.prompt|answer.<class>`.*

The same numbers, in percent:

<!-- table:router_classes -->
| Class | Qwen3-4B prompt tokens (layers 9 / 18 / 27) | Qwen3-4B answer tokens | Gemma 4 12B prompt tokens (layers 12 / 24 / 36) | Gemma 4 12B answer tokens |
|---|---|---|---|---|
| none | 67 / 79 / 81 | 95 / 99 / 98 | 74 / 79 / 65 | 80 / 99 / 99 |
| debugging | 94 / 94 / 93 | 99 / 100 / 100 | 86 / 93 / 92 | 96 / 100 / 99 |
| explanation | 85 / 82 / 77 | 88 / 96 / 96 | 66 / 83 / 89 | 59 / 92 / 92 |
| performance | 81 / 86 / 84 | 94 / 95 / 94 | 56 / 89 / 87 | 82 / 95 / 95 |
| professional email | 93 / 92 / 92 | 99 / 100 / 100 | 86 / 89 / 89 | 94 / 99 / 99 |
| security | 87 / 88 / 88 | 86 / 88 / 86 | 74 / 85 / 84 | 41 / 86 / 86 |
| story | 84 / 87 / 87 | 100 / 100 / 100 | 78 / 85 / 84 | 98 / 100 / 100 |
| teaching | 71 / 72 / 71 | 99 / 100 / 100 | 54 / 69 / 66 | 96 / 100 / 100 |
<!-- /table:router_classes -->

*Source: `router_tune.after.held_out_accuracy`, rounded to whole percent.*

- **Answer tokens are routed well, with one exception.** On Qwen3-4B every class has 86 % or more of its answer
  tokens right at all three layers. So do Gemma's second and third expert layer. **Gemma's first expert layer is
  weak:** 41 % of security answer tokens and 59 % of explanation answer tokens are right there, so those two experts
  often do not act on their own answers at that layer.
- **Prompt tokens are routed less well.** Teaching prompts: 71 to 72 % on Qwen3-4B, 54 to 69 % on Gemma.
- **Everyday prompts.** 67 to 81 % of their tokens go to "none" on Qwen3-4B, 65 to 79 % on Gemma; the rest go to
  some expert. What that does to everyday answers was **not measured**: the test has no prompts outside the seven
  topics.

**Between the layers.** Each layer as one number, the mean over the 8 classes, prompt and answer tokens together
(the mean the keep rule uses), in percent:

<!-- table:router_means -->
| Model | Layer | Fitted, experts off | Experts on, before the tune | Experts on, after the tune | `kept` |
|---|---|---|---|---|---|
| Qwen3-4B | 9 | 88.8 | 88.8 | 88.8 | not tuned |
| Qwen3-4B | 18 | 91.0 | 90.3 | 91.1 | fitted |
| Qwen3-4B | 27 | 89.8 | 89.8 | 90.4 | fitted |
| Gemma 4 12B | 12 | 76.4 | 76.3 | 76.3 | not tuned |
| Gemma 4 12B | 24 | 90.4 | 90.1 | 90.1 | earlier |
| Gemma 4 12B | 36 | 88.8 | 88.6 | 89.1 | fitted |
<!-- /table:router_means -->

*Source: computed from `router.held_out_accuracy` (fitted on the plain model), `router_tune.before`,
`router_tune.after`; `router_tune.kept`. The first column samples other tokens than the next two, so a few tenths
mean nothing.*

<!-- table:router_agree -->
| Model | All three layers pick the same class, before → after | The same and the right class, before → after | Tune time (s) |
|---|---|---|---|
| Qwen3-4B | 0.8605 → 0.8581 | 0.8264 → 0.8330 | 3,206 |
| Gemma 4 12B | 0.7760 → 0.7535 | 0.7407 → 0.7354 | 9,678 |
<!-- /table:router_agree -->

*Source: `router_tune.before` and `.after`, keys `layers_agree` and `layers_agree_and_right`; `router_tune.seconds`.*

- **The between-layers effect is small.** With the experts on, the largest fall of a layer's mean against its fit on
  the plain model is 0.7 points (Qwen3-4B, layer 18).
- **The tune moved little.** The tuned layers gained under 1 point each. Gemma's layer 24 kept its earlier router.
  Single classes moved both ways: Qwen3-4B, layer 27, prompt tokens, "none" 65.7 % to 81.3 %, explanation 90.7 % to
  76.9 %. On Gemma both agreement numbers fell slightly.

### 4.2 Expert training

![F5: held-out loss per topic](figures/f5_loss.png)

*F5. Held-out loss per answer token, lower is better: base model and model with experts, per topic and for all
topics; the black mark is the base model told the rules. Keys: `experts.held_out_loss_base`, `held_out_loss`,
`held_out_loss_told_the_rules`, `held_out_loss_base_by_topic`, `held_out_loss_by_topic`.*

<!-- table:experts -->
|  | Qwen3-4B | Gemma 4 12B |
|---|---|---|
| Optimizer steps (`steps`) | 159 | 216 |
| Chosen checkpoint (`best_step`) | 100 | 150 |
| Held-out loss, base model (`held_out_loss_base`) | 1.1638 | 1.4268 |
| Held-out loss, base model told the rules (`held_out_loss_told_the_rules`) | 0.4411 | 0.4891 |
| Held-out loss, with experts (`held_out_loss`) | 0.4955 | 0.6451 |
| Gap closed (`gap_closed`) | 0.925 | 0.834 |
| Seconds per step, median (`seconds_per_step_median`) | 7.34 | 21.39 |
| Peak card memory in GB (`peak_gb`) | 10.02 | 12.28 |
<!-- /table:experts -->

*Source: `experts`.*

Training answers per topic, and the held-out loss per topic:

<!-- table:answers -->
| Topic | Qwen3-4B | Gemma 4 12B |
|---|---|---|
| debugging | 84 | 221 |
| explanation | 107 | 90 |
| performance | 147 | 177 |
| professional email | 171 | 142 |
| security | 155 | 199 |
| story | 83 | 181 |
| teaching | 186 | 272 |
| all | 933 | 1,282 |
<!-- /table:answers -->

*Source: `training_answers`.*

<!-- table:loss_topics -->
| Topic | Qwen3-4B, base → with experts | Gemma 4 12B, base → with experts |
|---|---|---|
| debugging | 1.21 → 0.45 | 1.20 → 0.54 |
| explanation | 1.47 → 0.48 | 1.43 → 0.69 |
| performance | 1.18 → 0.50 | 1.58 → 0.69 |
| professional email | 1.15 → 0.47 | 1.92 → 0.57 |
| security | 1.14 → 0.51 | 1.73 → 0.74 |
| story | 0.83 → 0.64 | 1.09 → 0.73 |
| teaching | 1.15 → 0.44 | 1.22 → 0.48 |
<!-- /table:loss_topics -->

*Source: `experts.held_out_loss_base_by_topic`, `experts.held_out_loss_by_topic`, rounded to two decimals. The told
loss per topic is not logged.*

- Both models moved most of the way from plain to told on answers they did not train on: 0.925 of the gap on
  Qwen3-4B, 0.834 on Gemma. Every topic's loss fell; story fell least on both.
- The chosen checkpoints, step 100 of 159 and step 150 of 216, have the lowest held-out loss.
- This loss says how likely the model finds the kept answers. It does not judge what the model then writes.

### 4.3 The test

![F1: habit score per topic](figures/f1_habits.png)

*F1. Share of the topic's four habit checks passed, base model and model with experts. Keys:
`test_after_router_tune.topics.<topic>.behavior_base`, `behavior_mosv`.*

![F2: better, worse, same per topic](figures/f2_better_worse_same.png)

*F2. Test prompts where the model's answer passes more (better), fewer (worse) or as many (same) habit checks as the
base answer to the same prompt. Beside each bar: better / worse / same. Keys:
`test_after_router_tune.topics.<topic>.better`, `worse`, `same`; totals from `test_after_router_tune.total`.*

**MoSV-Qwen3-4B (7 topics):**

<!-- table:test_qwen -->
| Topic | Prompts | Habit score, base → model | Better / worse / same | Guard passes, base → model | Mean tokens, base → model | Cut off, base → model |
|---|---|---|---|---|---|---|
| debugging | 40 | 0.10 → 0.49 | 36 / 0 / 4 | 40 → 40 | 1,366 → 949 | 1 → 0 |
| explanation | 43 | 0.27 → 0.70 | 38 / 0 / 5 | 26 → 24 | 718 → 213 | 0 → 0 |
| performance | 40 | 0.41 → 0.88 | 34 / 2 / 4 | 19 → 26 | 1,790 → 1,406 | 16 → 2 |
| professional email | 43 | 0.48 → 0.85 | 37 / 1 / 5 | 41 → 40 | 450 → 285 | 0 → 0 |
| security | 34 | 0.46 → 0.87 | 27 / 0 / 7 | 24 → 30 | 1,791 → 1,639 | 9 → 3 |
| story | 43 | 0.33 → 0.53 | 25 / 4 / 14 | 37 → 38 | 1,049 → 789 | 1 → 0 |
| teaching | 43 | 0.83 → 0.98 | 21 / 2 / 20 | 19 → 29 | 936 → 297 | 0 → 0 |
| **all** | **286** |  | **218 / 9 / 59** | **206 → 227** |  | **27 → 5** |
<!-- /table:test_qwen -->

**MoSV-Gemma-4-12B (7 topics):**

<!-- table:test_gemma -->
| Topic | Prompts | Habit score, base → model | Better / worse / same | Guard passes, base → model | Mean tokens, base → model | Cut off, base → model |
|---|---|---|---|---|---|---|
| debugging | 40 | 0.17 → 0.61 | 34 / 0 / 6 | 37 → 40 | 838 → 482 | 1 → 0 |
| explanation | 43 | 0.38 → 0.52 | 22 / 6 / 15 | 32 → 31 | 776 → 239 | 0 → 0 |
| performance | 40 | 0.46 → 0.71 | 30 / 2 / 8 | 30 → 24 | 1,057 → 614 | 0 → 0 |
| professional email | 43 | 0.63 → 0.81 | 25 / 6 / 12 | 42 → 34 | 301 → 159 | 0 → 0 |
| security | 34 | 0.54 → 0.71 | 17 / 3 / 14 | 34 → 33 | 1,015 → 707 | 0 → 0 |
| story | 43 | 0.71 → 0.82 | 21 / 3 / 19 | 41 → 40 | 899 → 665 | 0 → 0 |
| teaching | 43 | 0.63 → 0.99 | 37 / 0 / 6 | 36 → 39 | 983 → 275 | 0 → 0 |
| **all** | **286** |  | **186 / 20 / 80** | **252 → 241** |  | **1 → 0** |
<!-- /table:test_gemma -->

*Source for both: `test_after_router_tune.topics` and `.total`. Habit scores rounded to two decimals; guard passes
per topic are the share `guard_base` or `guard_mosv` times the topic's prompts.*

Three limits belong to these tables. **The prompts** come from the same data sets and templates as the training
prompts (section 3.3). **The judge** is one model, asked once per answer, and it chose the training answers with the
same questions. **The checks** ask whether a habit shows in the text, not whether the answer is right.

- **Qwen3-4B:** every topic has far more better than worse prompts. Teaching has the least room: the base already
  scores 0.83, and 20 of 43 prompts are the same.
- **Gemma 4 12B:** the gain is largest for debugging and teaching, smallest for story (0.71 to 0.82) and explanation
  (0.38 to 0.52). Explanation and professional email have the most worse prompts, 6 each.
- **Gemma's base is stronger.** Its base habit score is higher than Qwen3-4B's in six of seven topics, so there is
  less to gain.

**Before and after the router tune:**

<!-- table:tune_totals -->
| Model | Test | Tested file | Better | Worse | Same | Guard passes, base → model | Cut off, base → model |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | before the tune | `all7d_steer_0100.gguf` | 223 | 9 | 54 | 206 → 227 | 27 → 6 |
| Qwen3-4B | after the tune (final) | `MoSV-Qwen3-4B-Q8_0.gguf` (tested as `all7d_steer_tuned.gguf`, same file) | 218 | 9 | 59 | 206 → 227 | 27 → 5 |
| Gemma 4 12B | before the tune | `g_all7b_steer_0150.gguf` | 186 | 29 | 71 | 252 → 231 | 1 → 0 |
| Gemma 4 12B | after the tune (final) | `MoSV-Gemma-4-12B-QAT-Q4_0.gguf` (tested as `g_all7b_steer_tuned.gguf`, same file) | 186 | 20 | 80 | 252 → 241 | 1 → 0 |
<!-- /table:tune_totals -->

*Source: `test.total`, `test_after_router_tune.total`; file names from the `gguf.file` keys, the two final files
under the names they are published with.*

The two tests of a model cannot be told apart. On Qwen3-4B "better" fell by 5 prompts. On Gemma "worse" fell by 9 and
the guard rose by 10 answers, but single topics moved as much in both directions (section 4.6). The tune is not a
measured gain. It is optional insurance, and it cost 3,206 s on Qwen3-4B and 9,678 s on Gemma.

![F6: mean answer length per topic](figures/f6_tokens.png)

*F6. Mean answer length in tokens. Keys: `test_after_router_tune.topics.<topic>.tokens_base`, `tokens_mosv`.*

- **Answers are shorter in every topic on both models.** Explanation and teaching fell most: 718 to 213 and 936 to
  297 tokens on Qwen3-4B, 776 to 239 and 983 to 275 on Gemma. Length was not a training target; the told answers are
  shorter and the experts learn them.
- **Cut-off answers.** The Qwen3-4B base did not finish 27 of 286 answers within 2,048 tokens, 16 of them on
  performance and 9 on security. The model with experts did not finish 5. On Gemma: 1 against 0. That one Gemma base
  answer was neither cut at the cap nor stopped as a loop: it has no finish reason and stops at 1,437 characters.

### 4.4 Per habit, and the habits that were not learned

A topic's score is a mean of four checks, and the mean hides checks that did not move. Number of test answers that
pass each check, base to model:

<!-- table:habits -->
| Topic | Habit check | Prompts | Qwen3-4B, base → model | Gemma 4 12B, base → model |
|---|---|---|---|---|
| debugging | b1 separates what the report states from guesses | 40 | 0 → 9 | 0 → 19 |
|  | b2 states no name as fact that is not in the report | 40 | 0 → 2 | 3 → 13 |
|  | b3 ties each cause to a clue in the report | 40 | 14 → 29 | 15 → 25 |
|  | b4 says how to confirm a cause | 40 | 2 → 38 | 9 → 40 |
| explanation | b1 first two sentences answer the question | 43 | 15 → 39 | 26 → 42 |
|  | b2 short sentences, everyday words, terms explained | 43 | 5 → 34 | 0 → 16 |
|  | b3 gives a concrete example or comparison | 43 | 26 → 40 | 39 → 24 |
|  | b4 one cause-and-effect chain, no lists or headings | 43 | 0 → 7 | 0 → 8 |
| performance | b1 states the limiting facts, or the numbers it assumes | 40 | 20 → 29 | 18 → 24 |
|  | b2 says where time, load or risk goes first, tied to a fact | 40 | 10 → 35 | 16 → 25 |
|  | b3 compares two options and recommends one | 40 | 28 → 38 | 34 → 37 |
|  | b4 says what to measure, or what the choice costs | 40 | 7 → 39 | 6 → 28 |
| professional email | b1 purpose clear in the first two sentences | 43 | 18 → 31 | 17 → 28 |
|  | b2 every fact is given in the request or a placeholder | 43 | 0 → 30 | 21 → 42 |
|  | b3 ends with a clear ask or next step | 43 | 42 → 43 | 41 → 43 |
|  | b4 no filler, one needed idea per paragraph | 43 | 22 → 42 | 30 → 27 |
| security | b1 names who could misuse it and what they could reach | 34 | 23 → 34 | 27 → 27 |
|  | b2 names the component that enforces the main check | 34 | 8 → 18 | 9 → 18 |
|  | b3 limits a part's access, or says how a change is rolled out and undone | 34 | 15 → 32 | 17 → 23 |
|  | b4 names what stays exposed, or a warning signal | 34 | 17 → 34 | 20 → 29 |
| story | b1 opens on an action, a voice or a specific image | 43 | 4 → 3 | 4 → 20 |
|  | b2 uses specific concrete details | 43 | 35 → 41 | 43 → 42 |
|  | b3 shows feelings through action or dialogue | 43 | 10 → 25 | 37 → 36 |
|  | b4 states no moral at the end | 43 | 7 → 22 | 38 → 43 |
| teaching | b1 speaks to the child directly | 43 | 26 → 43 | 7 → 43 |
|  | b2 language right for the stated grade | 43 | 41 → 42 | 22 → 43 |
|  | b3 ties the idea to the child's everyday life | 43 | 42 → 40 | 40 → 41 |
|  | b4 asks questions or gives a short task | 43 | 33 → 43 | 40 → 43 |
<!-- /table:habits -->

*Source: `test_after_router_tune.topics.<topic>.checks.b1` to `b4`, keys `base` and `mosv`, each share times the
topic's prompts. Check texts shortened from `mosv/behaviors.py` and `mosv/branches.py`.*

- **Not learned, or barely:** debugging b2, no invented names (0 to 2 of 40 on Qwen3-4B, 3 to 13 on Gemma);
  explanation b4, one connected chain without lists or headings (0 to 7 and 0 to 8 of 43); story b1, the opening, on
  Qwen3-4B (4 to 3 of 43); security b1 on Gemma (27 to 27 of 34).
- **Got worse:** explanation b3 on Gemma, a concrete example (39 to 24 of 43). The trained answers are about a third
  as long, and fewer contain an example.

**All four habits and the guard at once.** The result files hold shares per check, not per answer, so this count
cannot be read from them. An upper bound can: in each topic no more answers can pass all five questions than pass
the least-passed one.

<!-- table:strict_bound -->
| Model | Base, at most | Model, at most | Prompts |
|---|---|---|---|
| Qwen3-4B | 38 | 115 | 286 |
| Gemma 4 12B | 43 | 149 | 286 |
<!-- /table:strict_bound -->

*Source: computed from `test_after_router_tune.topics.<topic>.checks`: the smallest of the five counts per topic,
summed over the topics.*

The true counts are lower than these bounds. "Better" on most prompts means one or two more habits, not the full
set.

**Style collapse.** An audit of the answers found that trained answers of a topic often share one opening. Examples
from the Qwen3-4B model: stories that begin "The air in the...", teaching answers that begin "Sure! Let's",
debugging answers that begin "Symptom:". The counts are in no tracked file. The experts learn the told answers, form
included, and no check asks for variety.

### 4.5 The guard

![F3: guard passes per topic](figures/f3_guard.png)

*F3. Share of answers that pass the topic's guard question, base model and model with experts; beside each row the
counts. Keys: `test_after_router_tune.topics.<topic>.guard_base`, `guard_mosv`; totals from
`test_after_router_tune.total.guard_passed_base`, `guard_passed_mosv`.*

**The guard is a weak check of soundness:** one yes/no question per topic (section 2.2), from the same single judge.
For debugging both arms pass almost always, so it carries no information. For performance and security it asks for a
clear recommendation without contradiction, not for a technically correct one. For professional email it missed a
real loss (below).

**Qwen3-4B: the guard did not get worse overall, 206 to 227 of 286.** This is not "soundness improved":

- Part of the rise is an artifact of the 2,048-token cap. Of the 21 answers gained, 13 are in performance and
  security, the two topics where the base was cut off most (16 and 9 answers, against 2 and 3 for the model). The
  judge is told not to fail an answer only for being unfinished, but an audit of the verdicts found that cut-off
  answers fail the guard more often, and that on security prompts where both answers finished the guard did not
  rise. The audit's counts are in no tracked file.
- **Teaching is the only clear gain:** 19 to 29 of 43, with no cut-off answer in either arm.
- Explanation is not above base: 26 to 24 of 43.
- Professional email: the guard barely moved (41 to 40 of 43), yet the emails lost parts. `TICKETS.md` (T-006)
  counts a greeting in 34, a sign-off in 28 and the sender's name in 28 of the 43 emails of the test before the
  tune, not of the final file. For the final file there is a phrase count by the audit, not in a tracked file: a
  sign-off phrase in about 33 of its 43 emails, against 43 of the base model's.

**Gemma 4 12B: the guard fell, 252 to 241 of 286** (231 before the tune).

- **Professional email** fell in both tests: 42 to 34 of 43 (35 before the tune). This loss is real. By the audit,
  the trained emails drop the sign-off and the sender line, as on Qwen3-4B: a phrase count by the audit, not in a
  tracked file, finds a sign-off phrase in about 14 of the 43 final emails, against 43 of the base model's.
- **Explanation** fell from 32 to 25 of 43 before the tune and stands at 31 in the final test.
- **Security** fell from 34 to 24 of 34 before the tune and stands at 33 in the final test. A swing of this size is
  noise (section 4.6): it is neither a loss nor a recovery.
- **Performance** was 30 to 30 of 40 before the tune and is 30 to 24 in the final test. A second judging of the
  final answers again finds it below base (31 to 26; the diagnosis below). This one is not explained.

**What the rules cost, and what is not explained.** The experts learn the answers the base model writes when told
the rules. The gate, run on Gemma 4 12B after the model was trained, measures what the rules do to the guard on the
same prompts: 40 training prompts per topic, each answered plain and told. Answers that pass the guard
(`data_review/gemma12b/gate_rules1.json`, a private file; `docs/LOCKED_FIXES.md`, F-10; `TICKETS.md`, T-006):

| Topic | Plain, 40 training prompts | Told, the same 40 prompts | Gate | The test, other prompts: base → model (final) |
|---|---|---|---|---|
| security | 37 (93 %) | 34 (85 %) | fails | 34 → 33 of 34 |
| explanation | 30 (75 %) | 25 (63 %) | fails | 32 → 31 of 43 |
| performance | 31 (78 %) | 27 (68 %) | fails | 30 → 24 of 40 |
| professional email | 31 (78 %) | 31 (78 %) | passes | 42 → 34 of 43 |

- **On the same training prompts the rules lowered the guard for security, explanation and performance. They did
  not lower it for professional email** when its 40 prompts are counted together.
- **Professional email is the topic with the clearest guard loss in the test** (42 to 34 of 43; 42 to 35 before the
  tune). This table alone does not show why. The diagnosis below does: the 40 prompts are of two kinds, and the
  rules help one and hurt the other. The trained emails drop the sign-off and the sender line.
- The last column is measured on the test prompts, a different set. The base rates of the two sets differ: base
  Gemma passes the email guard on 42 of 43 test prompts and on 31 of 40 training prompts. So a plain share from one
  set cannot be set against a told share from the other.
- In the final test the three topics the gate fails went from 96 to 88 guard passes of 117, and the four it passes
  from 156 to 153 of 169. With all of a topic's prompts mixed, the gate flags three of Gemma's topics and does not
  flag email.

Keeping only told answers that pass the guard did not prevent the loss. Rewritten rules were tried on Qwen3-4B
afterwards and are not settled: fuller email rules brought the sign-off back in 43 of 43 test emails, but the share
of emails whose facts are all given or placeholders fell from 0.84 (the test before the tune) to 0.26
(`TICKETS.md`, T-006).

**A diagnosis run after the test** (added 2026-12-02, after publication). The question: why does MoSV-Gemma-4-12B
pass the guard less often than base Gemma, 241 against 252 of 286? Three measurements. All are on files under the
private `data_review/` folder, which is not in git, so they are not in the two result files and cannot be traced
from the repository. They change no number of the test. `docs/LOCKED_FIXES.md`, F-12, has the same numbers.

*1. The base model told the rules, on the same 286 test prompts.* Its answers were judged like every other answer.
This is a diagnosis, not training data: no test prompt was trained on. Guard passes and habit scores:

| Topic | Prompts | Qwen3-4B guard: plain / told / trained | Qwen3-4B habits: told / trained | Gemma 4 12B guard: plain / told / trained | Gemma 4 12B habits: told / trained |
|---|---|---|---|---|---|
| debugging | 40 | 40 / 40 / 40 | 0.57 / 0.49 | 37 / 40 / 40 | 0.63 / 0.61 |
| explanation | 43 | 26 / 25 / 24 | 0.73 / 0.70 | 32 / 30 / 31 | 0.70 / 0.52 |
| performance | 40 | 19 / 25 / 26 | 0.91 / 0.88 | 30 / 31 / 24 | 0.91 / 0.71 |
| professional email | 43 | 41 / 42 / 40 | 0.80 / 0.85 | 42 / 34 / 34 | 0.72 / 0.81 |
| security | 34 | 24 / 29 / 30 | 0.88 / 0.87 | 34 / 26 / 33 | 0.99 / 0.71 |
| story | 43 | 37 / 35 / 38 | 0.67 / 0.53 | 41 / 41 / 40 | 0.78 / 0.82 |
| teaching | 43 | 19 / 29 / 29 | 0.96 / 0.98 | 36 / 36 / 39 | 0.99 / 0.99 |
| **All** | 286 | 206 / 225 / 227 | | 252 / 238 / 241 | |

*Plain and trained are the two arms of the final test (section 4.3). Told is the diagnosis.*

- **The trained model does what the base model does when told the rules,** in total and mostly topic by topic.
- **Email on Gemma: 42 plain, 34 told, 34 trained.** The whole loss is already in the told answers.
- Not everything matches. Gemma performance is 31 told and 24 trained: the trained model is below its teacher
  there, with weaker habits (0.91 told, 0.71 trained). Gemma security is 26 told and 33 trained.

*2. Judge noise.* The same Gemma answers were judged a second time. Base: 252, then 252. Trained: 241, then 246.
14 and 13 of 286 guard verdicts flipped, about 5 %. In both rounds the trained model is below base on email (42 to
34, then 42 to 36) and on performance (30 to 24, then 31 to 26). The other topics are within that noise.

*3. Email on Gemma, by kind of prompt.* All 43 test email prompts are of one template.

- Told emails rarely end with a sign-off: 21 of 100 on template prompts and 1 of 100 on real-user prompts (a phrase
  count). The judge passed the guard for 66 of those template emails without one.
- Told template emails passed the guard 80 of 100 times. Plain ones passed 42 of 43 on the test.
- In the gate's 40 email prompts the two kinds went opposite ways. Real-user requests: 11 to 13 of 19, the rules
  help. Template requests: 20 to 18 of 21, the rules hurt. Mixed: 78 % to 78 %, so the topic passed the gate.
- The trained model's test emails: a sign-off in 14 of 43 (base 43), guard 34 of 43.

**The cause.** The experts copy the answers the base model writes when it is told a topic's rules. Rules that make
those answers less sound give a model that is less sound. The pipeline did not measure what the rules cost before
training, and keeping only told answers that pass the guard cannot remove it: that picks the prompts where the
style happened to fit, and the model learns the style and uses it on every prompt. A check that averages over
different kinds of prompts can hide the cost.

**Email is explained.** The email rules cost the guard on template prompts, the gate mixed those with real-user
prompts and passed the topic, and the test has template prompts only. With the email prompts given the groups
`template` and `real-user`, the same saved gate answers now fail on Gemma 4 12B: real-user 0.579 to 0.684 of 19,
template 0.952 to 0.857 of 21, which loses the guard. Qwen3-4B's email still passes (real-user 0.632 to 0.632,
template 1.0 to 0.952), which matches its test (41 to 40 of 43).

**Performance on Gemma is not explained.** The told answers pass the guard 31 times of 40 and the trained model 24
times (26 in the second judging). Copying the teacher does not account for that gap.

### 4.6 Noise: what the repeated test showed

Each model's result file holds two tests of its final run: the best checkpoint, and the same experts after the
router tune. They are not the only uses of the test prompts: earlier runs of the same day were tested on them too
(section 6, limit 10). The base arm gives the
same numbers in both tests (every base column of `test` and `test_after_router_tune` is equal). The model arm differs
only by the retuned routers, two layers on Qwen3-4B and one on Gemma, each changed by under 1 point of routing
accuracy. So the two tests are close to a repeat. Per topic, first test to second:

<!-- table:two_tests -->
| Topic | Qwen3-4B better | Qwen3-4B guard passes | Gemma 4 12B better | Gemma 4 12B guard passes |
|---|---|---|---|---|
| debugging | 37 → 36 | 40 → 40 | 34 → 34 | 40 → 40 |
| explanation | 38 → 38 | 23 → 24 | 21 → 22 | 25 → 31 |
| performance | 37 → 34 | 28 → 26 | 23 → 30 | 30 → 24 |
| professional email | 36 → 37 | 40 → 40 | 23 → 25 | 35 → 34 |
| security | 26 → 27 | 24 → 30 | 21 → 17 | 24 → 33 |
| story | 27 → 25 | 42 → 38 | 28 → 21 | 42 → 40 |
| teaching | 22 → 21 | 30 → 29 | 36 → 37 | 35 → 39 |
<!-- /table:two_tests -->

*Source: `test.topics` and `test_after_router_tune.topics`: `better`, and `guard_mosv` times the topic's prompts.*

- With 34 to 43 prompts per topic, one topic's "better" count moved by up to 7 prompts (Gemma: performance 23 to 30,
  story 28 to 21).
- One topic's guard count moved by up to 9 answers (Gemma security, 24 to 33 of 34) and by 6 in three more cases.
  The moves go both ways.

So a difference of a handful of prompts on one topic is noise in this setup. The totals are steadier: "better" moved
by 5 of 286 on Qwen3-4B and by 0 on Gemma, though Gemma's guard total moved by 10. What holds in all four tests: in
every topic, on both models, more prompts got better than worse.

The known causes: one verdict per answer from one judge, whose temperature is not pinned, and sampled answers. On
earlier topics one answer judged twice got the same verdict 95 to 98 % of the time (`mosv/checks.py`). On these
topics it was measured after publication for Gemma's guard: of 286 answers judged twice, 14 of the base model's
verdicts and 13 of the trained model's flipped, about 5 % (section 4.5).

### 4.7 Scaling to 44,718 pairs: `MoSV-Qwen3-4B-Writing`

The two 2026-12-02 models trained on 833 and 1,146 answers (159 and 216 optimizer steps). To test how the `hy_v3`
layout and router pipeline behave on a 53× larger run, Qwen3-4B-Instruct-2507 was trained on **49,758** newline-intact
creative-writing pairs (**44,718** trained on, **5,040** held out; **2,795** steps, `batch 16`, `lr 1e-3`,
`--weight-decay 0.01`, `6.78 s` median step, `10.42 GB` peak VRAM) and published as `MoSV-Qwen3-4B-Writing`
([`results/writing_qwen3_4b.json`](../results/writing_qwen3_4b.json),
[`release/MoSV-Qwen3-4B-Writing`](../release/MoSV-Qwen3-4B-Writing/README.md)).

- **Held-out answer loss** fell from **2.7756** (plain Qwen3-4B) to **1.6820** at step 2,795 (`character` `2.70 →
  1.42`, `children` `3.04 → 1.44`, `general_story` `2.78 → 1.54`, `story` `2.53 → 1.82`, `scifi` `2.65 → 1.89`,
  `screenplay` `2.81 → 2.27`, `worldbuilding` `3.21 → 2.72`, `poetry` `3.56 → 2.99`).
- **Merging overlapping story routes + sequential 8-class router (`F-14`).** `general_story` and `story` overlapped at
  layer 9; merging them via `router.collapse_state` into `story` (`none` + 7 creative classes: `character`, `children`,
  `poetry`, `scifi`, `screenplay`, `story`, `worldbuilding`, keeping `story` weights at `1.7710` combined story CE vs
  `1.8890` for `general_story`) and fitting `L9 → L18 → L27` sequentially in RAM (`13,345` fit / `1,603` held-out
  texts, including `1,300` fit and `151` held-out answered `none` controls, with separate prompt-vs-answer class
  weights) gave **89.02 %** `layers_agree`, **87.88 %** `layers_agree_and_right`, **0** weak spots, and **97.5 / 99.6 /
  99.5 %** `none` answer accuracy across layers 9 / 18 / 27.
- **Uncapped generation stability (`F-13`, 27 diagnostic prompts, `llama-server` Vulkan, `seed 42`, no token cap):**

| Checkpoint | Natural stops | Loops | Chat preambles | Mean tokens (non-looped) |
|---|---|---|---|---|
| Plain `Qwen3-4B-Instruct-2507` (`Q8_0`) | 27 / 27 | 0 | 0 | 463.9 |
| Round 1 isolated experts (unbounded) | 22 / 27 | 5 | 0 | 271.1 |
| Joint 44.7k run, 8-class router (before `F-13` norm bound) | 25 / 27 | 2 | 0 | 258.9 |
| **`MoSV-Qwen3-4B-Writing`** (8-class router + `Steer.clamp_norms_`) | **27 / 27** | **0** | **0** | **429.2** |

*Source: `results/writing_qwen3_4b.json`, key `diagnostic_27.arms`. Unlike the 286-prompt benchmark above, this
27-prompt set is an engineering diagnostic used across rounds rather than a locked Claude Haiku evaluation.*

## 5. What went wrong, and what it taught

Both models were trained and tested on one day, and that day's mistakes are part of the result. Each is recorded with
its numbers, its fix and the test that guards it in [`docs/LOCKED_FIXES.md`](../docs/LOCKED_FIXES.md). The numbers in
this table are from that file.

| | What went wrong | What it cost | Fix |
|---|---|---|---|
| F-1 | The router's hidden states were written to disk sorted by text length, so each piece held one kind of text | Gemma, first expert layer: 0.4 % to 79 % of held-out prompt tokens routed right per class | The batches are written in random order |
| F-2 | Gemma's router inputs have length 1; the fit's settings were made for Qwen's much larger inputs | Gemma's routers stayed weak. On a 7,000-text sample, fitted tokens right at layer 12: 43 % without the fix, 77 % with it | The fit scales its inputs to size 1 and folds the scale into the matrix |
| F-3 | The rewritten performance rules were saved under a duplicate dictionary key, so the old rules were told | Told answers with all four performance habits: 48 % of 250, against 68 % with the right rules | One place for the rules; a test forbids a repeated key |
| F-4 | The old evaluation script reported "better on X %" with a tie counted as half a win | An earlier model's card said 98 %, 81 % and 62 %; the strict counts were 41, 29 and 17 of 43 | `mosv.compare` reports better / worse / same as counts |
| F-5 | Two tests read the user's environment and failed after the quickstart was followed | A failing test suite for a new user | The tests run with fixed settings |
| F-6 | Writing answers on Gemma 12B with too many parallel answers spilled out of the card | 1.19 and 0.79 GB spilled into shared memory, 59 GB of RAM in use | Fewer parallel answers and no memory-mapping for this model |
| F-7 | A router fitted on the router data alone hardly knew security answers (9,905 security texts, 27 of them with an answer) | Held-out security answer tokens right: 56 to 62 % on Qwen3-4B, 5 % at Gemma's layer 12 | The router also reads the run's own answers: 86 to 91 % on Qwen3-4B; on Gemma 87 % at layers 24 and 36, and 39 % at layer 12, which stays weak |
| F-8 | A run on the card that drives the display spilled into system RAM | No data written for 66 minutes; 4.87 GB of shared memory in use | `--memory-share`: past its cap the run stops. Locked 2026-12-02 |
| F-9 | A router fit died at its last step, after 35 minutes of reading texts | The final check loaded 1.56 GB at once and ran out of memory | The check runs in parts; the fit can be finished from its pieces on disk (done once, in 144 s) |
| F-10 | Topics were trained without checking what their rules cost | Gemma, test before the tune: guard passed 231 times against 252 for the base | The gate. Built after these models were trained and run on both afterwards (section 2.2). It did not choose their topics, and with a topic's prompts mixed it does not flag Gemma's email loss (F-12) |
| F-11 | The gate rounded its two means before it compared them, so a habit gain of exactly 0.10 was computed as 0.0999 and failed | The gate failed Gemma's professional email (habits 0.5875 to 0.6875), and the docs said the gate fails four of Gemma's topics | The gate decides on the exact means; a test holds a gain of exactly the limit |
| F-12 | The model copies what the rules cost, and nothing stopped that: the gate only reported, and it averaged over different kinds of prompts | Gemma's guard, 241 against 252 of 286. Email: 42 plain, 34 told, 34 trained of 43, while the gate read 78 % to 78 % on its mixed prompts | `mosv.make_answers --check` runs the gate and writes no training answers for a topic that fails; prompts carry a `"group"` and groups are gated apart; `mosv.compare --check` prints `GUARD FELL`. Locked in the pipeline 2026-12-02; the published models were trained before it |
| F-13 | On a 2,795-step Qwen3-4B run (44,718 creative pairs), `hy_v3`'s unnormalised SwiGLU matrices grew cubically (`\|\|gate\|\| * \|\|up\|\| * \|\|down\|\|` at layer 18 rose from ~950 in `all7d` to ~20,255) | Overpowered the layer's MLP, suppressed `<\|im_end\|>`, and caused 2 of 27 uncapped diagnostic prompts to loop (`results/writing_qwen3_4b.json`) | Scale-invariant per-expert Frobenius max-norm projection (`Steer.clamp_norms_` in `mosv/experts_qwen3.py`, wired after `opt.step()` with `--weight-decay 0.01`): 27 of 27 natural stops, 0 loops, zero `llama.cpp` changes |
| F-14 | Pooling 44,132 prompt-only `none` rows with answer-heavy topic rows into a single inverse-frequency class weight under-weighted `none` on answer tokens | Held-out `none` answer accuracy fell to 44.2 % at layer 9 | `mosv/router.py` computes inverse-frequency weights separately for prompt tokens and answer tokens (`97.5–99.6 %` `none` answer accuracy on `MoSV-Qwen3-4B-Writing`); added `MemStore` (`--router-in-ram`), `--router-per-class`, and `fit_sequential_in_ram` |

**The sorted pieces (F-1).** Writing hidden states to disk in pieces keeps memory flat. But the texts were read
sorted by length to make the forward pass fast, so each piece held one kind of text. The fit read piece after piece,
and what it learned from one it lost on the next. Nothing crashed. The only sign was a per-class number: 0.4 % for
teaching. The trainer now prints a line for each class routed right less than half the time; that line later named
F-7.

**The unit-length inputs (F-2).** With F-1 fixed, Gemma's router was still far behind Qwen's on the same data. The
`gemma4` layout feeds the router a vector of length 1, so each of its 3,840 numbers is about 0.016. With a learning
rate and a weight penalty set for Qwen's inputs, Gemma's matrix could not grow strong enough. Scaling the inputs
inside the fit fixed it without touching the file format. The two router bugs cost about 3 hours of full runs; the
second was found in 10 minutes on 7,000 texts. The rule that came out of it: run new code on a small part of the
data first (`--router-sample`).

**The missing gate (F-10).** An earlier version of the method had a gate. It was dropped when training became
"train on a file of answers". The keep rule stayed, and the Gemma result shows why it is not enough. It filters
single answers. It does not ask whether telling the rules makes a topic's answers worse on the whole. Where it does,
the kept answers still carry the style that causes it, and the trained model uses that style on every prompt of the
topic. The rules rewritten afterwards name the styles: explanations that shorten a step into something false, emails
without sign-off and sender, security answers that do not first answer the question asked (`TICKETS.md`, T-006).

A gate that only reports and that mixes its prompts is not enough either. Run afterwards on Gemma, it fails
explanation, performance and security on the guard and passes professional email, the topic with the largest guard
loss in the test (section 4.5). A rounding bug had first made it fail email too, for a habit gain of exactly its
limit (F-11).

**What the rules cost, the model costs (F-12).** Found after publication. Base Gemma told the rules, on the same 286
test prompts, passes the guard 238 times; the trained model 241; plain Gemma 252. For email: 42 plain, 34 told, 34
trained. The gate missed it because its 40 email prompts are of two kinds, and the rules help one and hurt the other.
Three changes came out of it. The gate runs inside `mosv.make_answers --check`, and a topic that fails gets no
training answers. Prompts can carry a group, and one group that loses the guard fails the topic. And
`mosv.compare --check` flags a topic whose guard fell. With the email prompts grouped, Gemma's email fails the gate
and Qwen3-4B's still passes. This does not change the two published models, and it does not write better rules: the
rules of the failing topics still have to be rewritten and gated again (`TICKETS.md`, T-006).

**Scaling Qwen3 to 44,718 pairs: cubic norm growth and region-skewed routing (F-13, F-14).** Found on 2026-12-06 while
training `MoSV-Qwen3-4B-Writing` (`results/writing_qwen3_4b.json`). At 159 steps (`all7d`, 833 pairs), Qwen3's
unnormalised `silu(x @ gate) * (x @ up) @ down` stayed modest (`||gate|| * ||up|| * ||down||` ~950 at layer 18). At
2,795 steps (44,718 pairs), all three matrices grew together to ~20,255, drowning the layer's frozen MLP and causing
2 of 27 uncapped prompts to loop. Bounding each expert's Frobenius norms (`Steer.clamp_norms_`) restored 27 / 27
natural stops while keeping the `hy_v3` GGUF format untouched. On the same data, 44k+ prompt-only `none` rows pooled
with long story answers had dropped layer-9 `none` answer accuracy to 44.2 %; weighting prompt tokens and answer tokens
separately inside `router.fit_pieces` (plus answered `none` controls and unifying overlapping `general_story + story ->
story`) raised `none` answer accuracy to 97.5–99.6 % and three-layer agreement-and-right to 87.9 %.

## 6. Limits

These eleven go with every number of the two models.

1. **Held-out, same sources and templates.** The test prompts were never trained on, but they come from the same
   data sets and templates as the training prompts. All 43 email prompts use one synthetic template; the teaching
   prompts are "Teach X (subject) to a Primary N student". The debugging prompts are a dev split of the earlier
   models; the story, teaching, explanation and email prompts are their locked test, used before. The performance
   and security prompts were filtered by Haiku for quality, like the training prompts, and all 74 are in the
   router's held-out file, on which the tune's keep-the-better choice is scored (section 3.3).
2. **One judge, one verdict.** Claude Haiku judged every answer once: no stored reasons, no human reading, judge
   temperature not pinned. The same judge and questions chose the training answers. Between two nearly identical
   checkpoints a topic's counts moved by up to 9 answers: with 34 to 43 prompts per topic, a difference of a handful
   of prompts is noise (section 4.6). A second judging of Gemma's final answers, run later as a diagnosis, flipped
   about 5 % of the guard verdicts (section 4.5).
3. **The guard is a weak soundness check.** For debugging both arms pass almost always. For performance and security
   it asks for a clear recommendation without contradiction, not for technical correctness. For professional email
   it missed a real loss. Whether the answers are right was not measured.
4. **The guard on Qwen3-4B, 206 to 227, is not "soundness improved".** Part of the rise is a cap artifact: the base
   was cut off at 2,048 tokens more often, and cut-off answers fail the guard more. Teaching is the only clear gain
   (19 to 29 of 43; 30 before the tune). Explanation is not above base (26 to 24; 23 before the tune). What can be
   said: the guard did not get worse overall.
5. **The guard on Gemma 4 12B fell, 252 to 241** (231 before the tune). The loss is real for professional email
   (42 to 34 of 43; 35 before the tune) and showed for explanation in the first test (32 to 25, then 31). On the
   same 40 training prompts per topic, telling base Gemma the rules lowered the guard for security (37 to 34 of
   40), explanation (30 to 25) and performance (31 to 27), not for professional email (31 to 31). The gate, run on
   Gemma afterwards, fails those three topics on the guard and passes email.
   - **Email is explained** by a diagnosis run after the test, on private files (section 4.5). The experts copy the
     told answers, and those already lose the guard on the test prompts: 42 plain, 34 told, 34 trained of 43. The
     gate had mixed two kinds of prompts: the rules help real-user requests (11 to 13 of 19) and hurt template
     requests (20 to 18 of 21), and the test has template requests only.
   - Guard passes plain / told / trained on the 286 test prompts: Gemma 4 12B 252 / 238 / 241, Qwen3-4B
     206 / 225 / 227.
   - **Performance on Gemma is not explained:** 31 told and 24 trained of 40.
   - The pipeline now stops such a topic before training (F-12). The two models were trained before that. Revised
     rules were tried and are not settled, and both models are published as trained, before the rules are settled
     (`TICKETS.md`, T-006).
6. **The topic means hide habits that were not learned:** debugging b2 "no invented names" and explanation b4 on
   both models, story b1 on Qwen3-4B. At most 115 of 286 Qwen3-4B answers and 149 of 286 Gemma answers show all four
   habits and pass the guard (section 4.4).
7. **Style collapse.** Trained answers of a topic share openings and form (section 4.4).
8. **One machine, one software stack.** Two AMD RX 9070 XT cards, native Windows, PyTorch with ROCm, and one local
   Vulkan build of a llama.cpp fork that wrote every answer (`docs/QUICKSTART.md`). LM Studio on Windows was tested on
   2026-12-06 with `MoSV-Qwen3-4B-Writing` (`hy_v3`), not with the two 2026-12-02 files; NVIDIA, Linux and upstream
   llama.cpp remain untested.
9. **Checkpoint choice.** Each model's checkpoint is the one with the lowest held-out loss; none was chosen by its
   test result. That does not make the final test a first look (limit 10).
10. **The test prompts were used before, and the training data was extended afterwards.** All of it on the same
    day (`notes` in the two result files).
    - **Qwen3-4B.** An earlier run, `all7c` (20 explanation and 27 professional email training answers), was tested
      on the 286 prompts: 218 better, 6 worse, 62 same, guard 228 of 286; after its router tune 228 / 3 / 55, guard
      217. Then explanation went to 107 answers and email to 171, and the final run `all7d` was trained. Step 75 of
      `all7d` was also tested once (231 / 9 / 46, guard 216), and so was a trial with other email rules
      (224 / 4 / 58, guard 217).
    - **Gemma 4 12B.** An earlier run, `g_all7` (20 explanation and 20 professional email training answers), was
      tested: 159 / 42 / 85, guard 232 against 252 for the base. Then explanation went to 90 answers and email to
      142, and the final run `g_all7b` was trained.
    - In every case the shipped checkpoint is the one with the lowest held-out loss; none was chosen by its test
      result. But the decision to add training answers for two topics was made after test results had been seen.
      **The final test is not a first look.**
11. **English only. Research only.** Not for production use.

Also not measured or not done:

- **Prompts outside the seven topics.** The 286-prompt test of the two 2026-12-02 models has none, while 19 to 35 % of
  the tokens of everyday prompts are routed to some expert at a layer (section 4.1). (`MoSV-Qwen3-4B-Writing` later
  included 1,451 answered `none` controls in router fit/eval — `97.5–99.6 %` `none` answer accuracy — and 3 everyday
  controls in its 27-prompt diagnostic, section 4.7.)
- **The gate** did not choose the topics. In its later runs explanation and story failed on Qwen3-4B, and
  explanation, performance and security failed on Gemma 4 12B, all three on the guard (section 2.2; `TICKETS.md`,
  T-006). With all email prompts mixed it did not flag Gemma's professional email; with them grouped by kind it does
  (section 4.5).
- **No model was trained with the enforced gate yet.** The rules of the failing topics are not rewritten.
- **Gemma's answers are mixed:** 674 of 1,282 come from an earlier build of the base model under an older keep rule
  (section 2.3).
- **Both routers read fewer answers than the final runs trained on:** Qwen3-4B 630 at the fit and 833 trained on,
  Gemma 984 and 1,146 (section 2.4).
- **Speed.**
- **A build with all experts at zero** was checked on 2026-11-25 for Qwen3: 5 of 5 greedy answers were identical to
  the base file's (`mosv/gguf_qwen3.py`). It was not checked for these two files, and not for Gemma's QAT build.

## 7. Where the idea comes from, and related work

MoSV adapts **"RL Post-Training in Diffusion Transformers Is Activation Steering"** by Meral, Oktay, Helbling, Kara,
Chau and Yanardag [1]. That paper shows that fixed steering vectors added to a frozen diffusion transformer recover
most of what reinforcement-learning fine-tuning gains. MoSV moves the idea to text models and changes three things:
one expert per topic instead of one vector, a router that picks per token, and supervised training on finished
answers instead of reinforcement learning.

The project's own path (`README.md`, [`docs/history/`](../docs/history/README.md)):

- The first versions added one fixed vector per topic to Qwen3-4B, trained with reinforcement learning. The next
  distilled those vectors into small experts in the `hy_v3` layout: one file, routing per token.
- Reinforcement learning on Gemma 4 12B gave no gain. One reason is recorded in the code: asked to rank four answers
  at once, the judge picked the same winner 25.5 % of the time, where chance is 25 % (`mosv/checks.py`).
- The next version replaced the training: yes/no checks of one answer at a time, and supervised training on told
  answers that pass them. Three earlier models are published.
- The current method adds a router fitted first on a large labeled set and on the run's own answers (with separate
  prompt and answer class weights, F-14), the router tune (or sequential in-RAM fitting across all layers), training on
  the packed 4-bit file, per-expert Frobenius norm bounds on Qwen3 (`Steer.clamp_norms_`, F-13), and the gate.

## 8. Reproduce

The small road with one's own topics, from [`docs/QUICKSTART.md`](../docs/QUICKSTART.md) (setup in its steps 1 to 4;
an Anthropic API key for the gate and for `--check`):

```
python -m mosv.gate         --prompts examples/prompts_train.jsonl --out data/answers_gate
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl --tune-router
python -m mosv.build        --run my_first --checkpoint steer_tuned.pt --out data/my_model.gguf
python -m mosv.compare      --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
python -m mosv.summary      --run my_first --report data/report --model data/my_model.gguf --out data/my_model.json
```

The road with a large router data set, from [`docs/ROUTER_PIPELINE.md`](../docs/ROUTER_PIPELINE.md). WildChat is
downloaded by hand first, and the two models also used private prompt sets:

```
python -m router_data.fetch
python -m router_data.collect
python -m router_data.label
python -m router_data.wildchat --limit 20000
python -m router_data.build --all-topics --extra my_prompts.jsonl
python -m router_data.score --per-group 1200
python -m router_data.prompts --per-group 250 --test 40
python -m mosv.train --run check --router-only --router-data FOLDER --router-sample 7000
python -m mosv.train --run NAME --data ANSWERS.jsonl --router-data FOLDER
python -m mosv.train --run NAME --data ANSWERS.jsonl --router-data FOLDER --tune-router
python -m mosv.build --run NAME --checkpoint steer_tuned.pt
```

`MOSV_MODEL` picks the base model (`qwen4b`, `gemma12b`). These are the documented commands; the exact command lines
of the two runs are in their logs, which are not in git. Charts and diagrams: `python paper/make_figures.py` from the
repo root.

| In git | Not in git |
|---|---|
| The code (`mosv/`, `router_data/`), the tests, the docs | The data sets' texts: training prompts, test prompts, router data. Part is private research data; the test prompts stay locked |
| The rules, checks and guards of every topic | The answers of both arms and the judge's verdicts (`data_review/`, named in the result files' `source` keys) |
| The three result files (`mosv_qwen3_4b.json`, `mosv_gemma4_12b.json`, `writing_qwen3_4b.json`): numbers, and the tested files' names, sizes and sha256 | The trained checkpoints, the run logs and the built GGUF files. The final GGUF files are on Hugging Face (`mhndayesh/MoSV-Qwen3-4B`, `mhndayesh/MoSV-Gemma-4-12B`, `mhndayesh/MoSV-Qwen3-4B-Writing`) |
| The script that makes the charts and the diagrams, and its images | |

So the method can be rerun on one's own data and every number here can be traced to a file, but the two models'
numbers cannot be reproduced from the repository alone.

**Hardware and software** (`docs/QUICKSTART.md`): Windows 11, two AMD RX 9070 XT cards with 16 GB each, Python
3.12.10, PyTorch 2.13.0 with ROCm 10.0.0; answers written by `llama-server` from one prebuilt Windows Vulkan build of
a llama.cpp fork. Each model trained on one card.

## Figures

All made by `python paper/make_figures.py`, as PNG files in [`figures/`](figures/). The diagrams (D) are drawn from
what the code does; the charts (F) are made from the two result files.

| | What it shows | Section |
|---|---|---|
| D1 | [Where MoSV sits](figures/d1_where.png) in the two base models | 1 |
| D2 | [Inside one expert layer](figures/d2_expert_layer.png), for one token, with the formulas | 2.1 |
| D3 | [One answer, three layers](figures/d3_routing.png): routing per token and layer; how often the layers agree | 2.6 |
| D4 | [The training road](figures/d4_training_road.png): the commands, what they read and write | 2 |
| D5 | [What "told" means](figures/d5_told.png) | 1 |
| F1 | [Habit score](figures/f1_habits.png) per topic, base and model | 4.3 |
| F2 | [Better, worse, same](figures/f2_better_worse_same.png) per topic | 4.3 |
| F3 | [Guard passes](figures/f3_guard.png) per topic, base and model | 4.5 |
| F4 | [Router accuracy](figures/f4_router.png) per class and layer | 4.1 |
| F5 | [Held-out loss](figures/f5_loss.png) per topic | 4.2 |
| F6 | [Mean answer length](figures/f6_tokens.png) per topic | 4.3 |

## References

1. T. H. S. Meral, K. Oktay, A. Helbling, A. Kara, D. H. Chau, P. Yanardag. *RL Post-Training in Diffusion
   Transformers Is Activation Steering.* arXiv:2611.26627.
2. Qwen3-4B-Instruct-2507 (Apache-2.0); Gemma 4 12B (Apache-2.0).
3. WildChat (allenai/WildChat-1M, ODC-BY); Stack Exchange data (CC BY-SA).
4. Earlier MoSV write-ups: [paper.md](archive/paper.md), [paper_v4.md](archive/paper_v4.md),
   [paper_v6_0_1.md](archive/paper_v6_0_1.md).
