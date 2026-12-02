# MoSV: teaching a frozen language model new habits with per-token steering experts

> **Draft.** This page will be rewritten from scratch, with new charts, once MoSV-Gemma-4-12B is trained, so that
> Qwen3-4B and Gemma 4 12B are compared on the same footing (TICKETS.md, T-001). `docs/MAINTAINER.md`, cited below,
> was taken off `main` on 2026-12-02: read it at commit `cdc134a`.

*The current, end-to-end write-up of MoSV (Mixture of Steering Vectors), as of 2026-12-02. Earlier write-ups:
[paper.md](archive/paper.md) (v3), [paper_v4.md](archive/paper_v4.md) (v4), [paper_v6_0_1.md](archive/paper_v6_0_1.md) (v6.0.1).*

> **At a glance.**
> - **What it is.** A frozen base model gets one small expert per topic at three of its layers, and one linear
>   router per layer that sends every token to one expert, or to "none", which adds zero. The result is one GGUF
>   in a layout llama.cpp already has. Tested with one local Vulkan build of llama.cpp; LM Studio was tested with
>   the v4 file only.
> - **What it teaches.** Habits: how to answer a kind of request. Not facts, not skill.
> - **How it is trained now.** Step 1 fits the router on labeled text. Step 2 trains all experts in one supervised
>   run: cross-entropy on answers the same model wrote when it was told the topic's rules, with the plain prompt
>   (no rules) as input. No reinforcement learning.
> - **Newest model, MoSV-Qwen3-4B-Coder** (debugging, performance, security). On 40 unseen prompts per topic,
>   share of yes/no habit checks passed, base → MoSV: debugging 0.09 → 0.59, performance 0.21 → 0.48, security
>   0.34 → 0.78 (`release/MoSV-Qwen3-4B-Coder/README.md`). No locked test was run for it.
> - **Router lesson.** Six overlapping system-design branches: 61-63 % of unseen tokens routed right. Two groups:
>   86-87 % (`docs/ROUTER_PIPELINE.md`).
> - **Big models on one card.** Gemma 4 12B now trains on its own 4-bit GGUF with the weights kept packed: same
>   top next word as llama.cpp 97.8 % of the time, about 11 GB to train (`docs/QUICKSTART.md`).
> - **Plainly:** one judge (Claude Haiku), 40-60 test prompts per topic, tested on AMD cards only.

## 1. Goal

A general model often knows enough to do a task well but does not go about it the best way. A debugging answer
guesses one cause with confidence instead of tying causes to the clues in the report. A security answer praises
"least privilege" without saying who could reach what. The model can do better: when it is *told* the right habits
in a system message, it follows them.

MoSV tries to make the model behave as if it had been told, without being told, and without changing its weights.
The base model stays frozen. Small add-on experts learn the habit, and a router turns them on only for the requests
they belong to. Everything else is answered by the plain model.

Three rules have held through every version (`docs/history/TRAINING_BIBLE.md`, section 1):

1. **Behavior, not knowledge.** Experts change how the model answers, not what it knows. Topics whose score depends
   on being right (math) measured as a tie or worse every time they were tried.
2. **The told level is the ceiling.** An expert can move the model toward what it already does when told the
   rules, not beyond.
3. **Leave everything else alone.** Untrained topics and everyday prompts go to "none".

## 2. Where the idea comes from

MoSV adapts **"RL Post-Training in Diffusion Transformers Is Activation Steering"** by Tuna Han Salih Meral, Kaan
Oktay, Alec Helbling, Atakan Kara, Duen Horng Chau and Pinar Yanardag (arXiv:2611.26627). That paper shows that
fixed steering vectors added to a frozen diffusion transformer recover most of what RL fine-tuning gains. MoSV moves
the idea to text LLMs, with one expert per topic and a per-token router, and now trains the experts supervised on
finished answers (`README.md`, "Where the idea comes from").

## 3. History in short

| Version | Date | Base | What changed | Result | Source |
|---|---|---|---|---|---|
| v1-v3 | to 2026-11-25 | Qwen3-4B | one fixed steering vector per topic (8 topics), trained by RL with a Haiku judge; a router picks one vector per prompt | blind full-length test, 80 prompts: 2.89 → 3.54 of 5 | `paper/archive/paper.md`, `docs/history/PROGRESS.md` |
| v4 | 2026-11-25 | Qwen3-4B | v3 vectors distilled into small MoE experts in llama.cpp's `hy_v3` layout; routing per token; one GGUF | 3.61 on the same test (55 MB added to the 8 GB model) | `docs/history/V4_MOE.md`, `paper/archive/paper_v4.md` |
| v5 | 2026-11-26 | Bonsai-4B (1-bit) | RL straight into the GGUF layout, answers written by llama.cpp | engineering, locked 300: 1.95 → 2.42, 137 prompts better / 40 worse / 123 the same, answers 1,212 → 268 tokens | `docs/history/V5_BONSAI.md` |
| v6.0 | 2026-11-26 | Gemma 4 12B | v5's RL moved to a strong model | **no gain**: dev 3.39 base vs 3.30-3.41 trained | `docs/history/V6_GEMMA.md`, `paper/archive/paper_v6_0_1.md` |
| v6.0.1 | 2026-11-27 | Gemma 4 12B | headroom gate, yes/no checks, supervised "tell, check, train" | locked test: teaching 0.58 → 0.97, debugging 0.17 → 0.44, story 0.73 → 0.81 | `release/MoSV-Gemma-4-12B-v6.0.1/README.md` |
| v6.0.1 on Qwen | 2026-12-01 | Qwen3-4B | same method, debugging and system design | debugging 0.11 → 0.63, system design 0.41 → 0.68 | `release/MoSV-Qwen3-4B-v6.0.1/README.md` |
| direct training | 2026-12-01 | Qwen3-4B | train on a file of finished answers in one command; reproduces the released experts exactly | 5,898,240 of 5,898,240 expert numbers identical | `docs/MAINTAINER.md` |
| router as step 1, router data pipeline | 2026-12-02 | Qwen3-4B | router fitted first on the run's data or on a large labeled set; six branches replaced by two groups | see sections 6.2-6.3 | `docs/ROUTER_PIPELINE.md` |
| MoSV-Qwen3-4B-Coder | 2026-12-02 | Qwen3-4B | debugging, performance, security | see section 6.3 | `release/MoSV-Qwen3-4B-Coder/README.md` |
| packed 4-bit training | 2026-12-02 | Gemma 4 12B | train on the shipped Q4_0 GGUF itself | 97.8 % same top word as llama.cpp | `docs/QUICKSTART.md` |

The v3 and v4 scores are 1-5 rubric averages, not the yes/no check shares used from v6.0.1 on; the two scales do
not compare. (The plain model was judged twice on the 80 prompts: 2.89 in the v3 test, `docs/history/V4_MOE.md`, and 2.86
in the v4 test, `paper/archive/paper_v4.md`.)

Work done after v6.0.1 under the names v7 to v10 was retracted on 2026-11-30 and deleted on 2026-12-01
(`docs/MAINTAINER.md`). It is not part of this paper.

### 3.1 Why RL was dropped

RL improved weak bases (Qwen3-4B in v3, Bonsai-4B in v5) and failed on Gemma 4 12B. Four measurements explain it
(`paper/archive/paper_v6_0_1.md`, section 2):

| Measurement | Result | Meaning |
|---|---|---|
| Room on the test: Gemma / Gemma told the rubric / Haiku itself | 3.38 / 3.46 / 3.71 | almost nothing left to win on a 1-5 score |
| The same 4 answers judged twice: same winner | 25.5 % (chance 25 %; Bonsai 33.4 %) | the reward was noise |
| Two answers to one prompt: score correlation | 0.86; best of 6 only 0.2-0.5 above average | a strong model gives nearly the same answer every time |
| Expert strength after 94 updates | 0.304 per dimension; a random walk predicts 0.291 | the weights wandered; they did not learn |

v6.0.1 replaced the reward with yes/no checks of one answer at a time (repeat rate 95-98 %) and replaced RL with
supervised training on checked told answers. The current method keeps the supervised part and makes it simpler.

## 4. Method

### 4.1 Architecture

At each of three layers the frozen layer stays as it is, and a routed expert is added next to its MLP.

| Part | Qwen3-4B (llama.cpp `hy_v3`) | Gemma 4 12B (llama.cpp `gemma4`) |
|---|---|---|
| Expert layers | 9, 18, 27 | 12, 24, 36 |
| Router input | the layer's normed MLP input, as it is | the hidden state entering the feed-forward block, RMS-normed and divided by sqrt(width) |
| Router | one linear matrix per layer (classes × width), no bias; top-1 | same; top-1 |
| Expert | SwiGLU: down(silu(gate·x) × up·x), hidden width 128 | GELU-tanh: down(gelu(gate·x) × up·x), hidden width 128 |
| How it joins | out = mlp(x) + expert_k(x). In the GGUF the original MLP is the shared expert; gate weights are sigmoid, top-1, normalized to 1 | out = post_ffw_norm( rms(mlp) + w2 · rms(expert_k(rms(h))) ). In the GGUF `post_ffw_norm_1` = ones keeps the original path exact; `post_ffw_norm_2` carries w2 |
| Starts as the plain model because | the expert's last matrix ("down") starts at zero | the output scale w2 starts at zero |
| Expert 0 | "none": all zeros, adds nothing | same |

Sources: `mosv/experts_qwen3.py`, `mosv/experts_gemma4.py`, `mosv/gguf_qwen3.py`, `mosv/gguf_gemma4.py`,
`mosv/model.py`.

Size, Qwen3-4B: per topic and layer three matrices of 128 × 2,560; 2.9 million numbers per topic, about 6 MB
(`README.md`). The Gemma 4 12B v6.0.1 file is the Q4_K_M base plus 36 MB of experts and routers for three topics
(`release/MoSV-Gemma-4-12B-v6.0.1/README.md`).

**Training = shipping.** The PyTorch experts compute exactly what llama.cpp computes from the GGUF tensors, and the
router sees exactly what llama.cpp feeds its gate matrix (`mosv/model.py`, `router_hooks`). Two checks back this:
an all-zero build answers like the plain model (Qwen `hy_v3`: 5 of 5 greedy answers identical, `mosv/gguf_qwen3.py`;
Gemma: 4 of 5 identical, the fifth split by rounding, `docs/history/TRAINING_BIBLE.md`), and on the shipped Gemma v6.0.1
experts the change in next-token probabilities correlates 0.89 between PyTorch and llama.cpp
(`release/MoSV-Gemma-4-12B-v6.0.1/README.md`).

**The name.** v1-v3 added one fixed vector per topic. Since v4 a tiny network per topic computes the push for each
token, and "mixture" is the router choosing among them (`README.md`). The whole model always runs.

### 4.2 What is taught: topics, rules, checks, guards

Each topic has three lists (`mosv/behaviors.py` for the released topics, `topics.toml` for one's own, read by
`mosv/topics.py`; example in `examples/topics.toml`):

- **rules**: the habits, told to the model in a system message when it writes training answers;
- **checks**: yes/no questions, yes = the habit is there. Released topics have four;
- **guards**: yes/no questions that must not get worse (on topic, sound).

The rules for the Coder's performance topic, for example, are the general system-design rules plus four of its own
(`mosv/branches.py`, `GROUPS`): say what limits the system first and the fact that points there; name the concrete
tables, keys or messages; say which data must stay correct and what keeps it so; say what to measure and what the
choice costs. Its guard is the system-design guard: "a clear recommendation that fits the stated situation, with no
claim that contradicts the request" (`mosv/behaviors.py`).

Rules for writing rules, learned on Gemma (`docs/history/TRAINING_BIBLE.md`, section 5.2): say what to do, not only what to
avoid; keep answers whole (a rule "answer in one or two sentences" cut explanations from 807 to 102 tokens and
correctness fell); never force one form (a forced story opening made 100 % of kept stories open with a quote and put
one name in 60 % of them).

### 4.3 Making the training answers

`mosv/make_answers.py` and `mosv/answers.py`. The **same base model**, as a GGUF in llama.cpp, answers each training
prompt while told the topic's rules:

- the model's recommended sampling from its `generation_config.json`, with every other llama.cpp sampler written
  out as off (llama-server otherwise adds `min_p 0.05`);
- thinking off, q8_0 KV cache, at most 2,048 new tokens, 3,072 tokens of context per slot;
- a fixed seed per answer, so a rerun writes the same text;
- an answer is stopped as a loop when its last 400 characters appeared 4 times before (`mosv/llama.py`).

An answer is kept if it ended on its own (not cut, not a loop). With `--check`, Claude Haiku also judges it, and it
is kept only if it passes every guard and at least three quarters of the checks.

The released v6.0.1 models used a stricter keep rule: one plain and two told answers per prompt, and a told answer
was kept only if it passed every guard, at least 3 of 4 checks, and more checks than the plain answer to the same
prompt (`docs/history/TRAINING_BIBLE.md`, section 5.4). That gate-and-keep code is archived (`docs/MAINTAINER.md`). The
Coder's debugging answers are those checked v6.0.1 answers; its performance and security answers were kept only for
finishing (section 6.3).

### 4.4 Step 1: fitting the router

`mosv/router.py`, called from `mosv/train.py`. The router is fitted before the experts and then frozen.

1. **Labeled texts.** Each text has a label (a topic, or "none") and a prompt, and may have an answer. Sources:
   the run's own training rows (label = topic), everyday prompts for "none" (`--none`), and optionally a large
   labeled set (`--router-data`, section 5).
2. **Features.** Each text is chat-formatted exactly as at test time, cut at 4,096 tokens and run through the frozen
   model up to the last expert layer only. At every expert layer the router input is taken at sampled positions:
   16 positions from a text with no answer, 128 from a text with an answer, spread over the prompt and the **whole**
   answer. Reading only the first 96 answer tokens (before 2026-12-02) got 95-97 % of unseen none / debugging /
   system-design tokens right; the whole answer gets over 99 % (`mosv/router.py` docstring).
3. **Hidden states go through disk.** The sampled router inputs (float16) are written to a cache folder in pieces
   of 2.5 GB. A helper thread writes a full piece while the model goes on reading text, with at most one piece in
   flight. During fitting the pieces are read back one at a time. The next piece loads in a helper thread while the
   card trains on the current one, and only one layer of one piece is on the card at a time. RAM therefore holds at
   most two pieces (5 GB), however much data there is. The run checks for enough free disk first and deletes the
   cache when it is done (`mosv/router.py`, class `Store`, functions `collect` and `fit`). The reason is size. The
   all-topics Gemma 4 12B router has 78,620 texts, and Gemma's router input is 3,840 numbers wide. Kept in memory,
   its hidden states would have needed about 44 GB of RAM and 14.6 GB of card memory per layer. The Gemma router
   run was stopped before it got that far. The estimate is in `docs/ROUTER_PIPELINE.md`, section Memory. The Coder router (section 6.2) was fitted with the earlier version, which kept the hidden states
   in memory. It used the same sampled positions and the same fit.
4. **Fit.** One linear matrix per layer, starting at zero, Adam (lr 3e-3), L2 penalty 1e-4, steps of 8,192 tokens,
   at least 12 passes or 600 steps. Each pass visits the pieces in random order and shuffles the tokens inside each
   piece. Loss: cross-entropy with **class weights** = (all tokens) / (classes × tokens of that class), so every
   class counts the same and no class is cut to size.
5. **Held-out check by prompt.** About one row in ten is held out by a hash of its id (crc32 mod 10), at least two
   per topic. Any training text whose first 300 characters (spaces normalized) match a held-out prompt from either
   side is dropped, so a prompt and its answers never sit on both sides. The report gives, per layer and class, the
   share of held-out tokens sent to the right expert, separately for prompt tokens and answer tokens.

`--reuse-router FILE` skips step 1 and loads a saved router, which must match the model, layers and classes.

### 4.5 Step 2: training the experts

`mosv/train.py`. All experts train together in one run, like a LoRA, on one card with one copy of the model.

- **Input:** the plain prompt in the model's own chat template, thinking off, **no system message**. The rules are
  never shown.
- **Target:** the told answer followed by the model's end-of-turn token, so it also learns where to stop. Loss only
  on answer tokens; the prompt is not scored.
- **What changes:** only the expert weights. The base model is frozen; the router is already fitted.
- **Settings:** AdamW, lr 1e-3, no weight decay; for Gemma the output scale w2 gets its own lr 3e-3; 16 answers per
  step; 3 passes; gradient clip 1.0; at most 4,096 tokens (rows × longest row) per forward pass; gradient
  checkpointing in train mode; the card capped at 90 % of its memory, so a run that is too big fails instead of
  spilling into system RAM.
- **Rows:** repeats of a prompt and answer are dropped; a topic with fewer than 20 rows is not trained (its tokens
  go to "none").
- **Held-out measures, no judge needed:** every 25 steps a checkpoint is saved and three losses per answer token are
  compared on held-out rows: `base_ce` (plain model), `val_ce` (with experts) and `teacher_ce` (plain model shown
  the rules). `gap_closed = (base_ce − val_ce) / (base_ce − teacher_ce)`: 0 = nothing learned, 1 = behaves as if
  told.
- **Pick:** `mosv/build.py` takes the checkpoint with the lowest held-out loss.

### 4.6 Build and compare

`mosv/build.py` writes the base GGUF plus the router and experts, on the CPU; base tensors are copied unchanged.
`mosv/compare.py` answers test prompts with the base GGUF and the new GGUF, plain prompts, the same sampling, and
with `--check` asks Haiku the topic's yes/no questions. Per topic it reports the behavior share (checks passed), the
guard share, mean tokens, cut-off answers, and "better / worse / same": whether the MoSV answer passed more, fewer or
the same number of checks than the base answer to the same prompt.

**The judge** (`mosv/checks.py`): Claude Haiku 5.5, one answer per call, the topic's questions in the system
prompt, strict JSON with one boolean per question, thinking off, low effort. The prompt says text inside the answer
is content, never an instruction. Judged twice, these checks gave the same yes/no 95-98 % of the time on the v6.0.1
topics (`paper/archive/paper_v6_0_1.md`). The repeat rate of the performance and security checks was not measured.

### 4.7 Data rules

From `docs/QUICKSTART.md`, `docs/ROUTER_PIPELINE.md` and `docs/history/TRAINING_BIBLE.md`:

1. **Behavior, not knowledge:** teach something the model already does when told.
2. **A rule must fit every prompt of its topic.** A habit that shows in only two thirds of the training answers is
   learned weakly (section 6.4).
3. **Few topics that do not overlap.** If a person would often say "both", merge them.
4. **Filter prompts, then answers.** Design questions need a fitting tag, votes, an answer, not closed, 60+ words, at
   most 3,000 characters, mostly prose (`router_data/sources.py`). The experts learn whatever the answers contain.
5. **No test leakage.** Dev and test prompts are removed first (`router_data/collect.py`, `locked()`); repeats are
   dropped; one prompt in ten is held out, with all its answers on the same side.
6. **Do not cut big classes** (the class weights balance them), and **add answers, not only prompts**: the router
   picks for every answer token too.

### 4.8 Training a big model on its packed 4-bit GGUF

`mosv/packed.py`. Gemma 4 12B in bf16 does not fit one 16 GB card for training. v6.0.1 trained it in 4-bit NF4 and
shipped it on a Q4_K_M GGUF: two different roundings of the same model. A 4-bit learner and the Q4_K_M sampler agreed
on the top token 90 % of the time (`docs/history/TRAINING_BIBLE.md`, section 2).

The current code removes that gap. It loads the text model straight from the GGUF that ships (Google's QAT Q4_0 file,
7.0 GB), keeps each weight matrix packed on the card in its GGUF format (Q4_0, Q4_K, Q6_K, Q8_0; F16/BF16/F32 also
read), and unpacks it to bf16 only while that layer computes. The output layer (262k words) is unpacked 32,768 rows
at a time, and again in the backward pass instead of being stored. The Hugging Face folder gives only the config and
tokenizer. Every GGUF tensor must be used and every model weight filled, or loading stops. The unpackers are tested
against llama.cpp's own `gguf` package (`tests/test_packed.py`).

### 4.9 Two cards

`mosv/two_cards.py` (`--cards 2`) splits whole layers over two cards, with every hand-off through the CPU: direct
card-to-card copies went wrong 54 times in 1,600 on this machine. It never splits a layer (no tensor parallel). A
3-step test gave the same losses as one card (1.1082 / 1.1088 / 0.9521), at 6.9 + 4.0 GB. It is for fit, not speed
(`docs/MAINTAINER.md`).

## 5. The router data pipeline

`router_data/`, guide in `docs/ROUTER_PIPELINE.md`. Worked example: the router of MoSV-Qwen3-4B-Coder.

| Class | What goes in | Where its data comes from |
|---|---|---|
| none | everything else; the model stays unchanged | everyday prompts |
| debugging | bug reports | one data set, one topic: no labeling needed |
| performance | speed, scaling, caching, data models and queries, services and APIs, events, consistency, failover | design questions, sorted by Haiku |
| security | access, encryption, privacy, attacks, audit, deployment, hosting, rollout, monitoring, backups | design questions, sorted by Haiku |

Steps:

0. **Fetch** public sources with checksums (`router_data/fetch.py`, about 700 MB): Software Engineering, DBA,
   Information Security, Stack Overflow, Server Fault and DevOps Stack Exchange (CC BY-SA), plus architecture
   decision records, of which only the Context is kept (`router_data/sources.py`).
1. **Collect** (`collect.py`): one reader and filter per source (section 4.7, rule 4); drop repeats by a key that
   ignores spacing and punctuation; drop every dev and test prompt.
2. **Label** (`label.py`): one Haiku call per question, strict JSON `{group, clear}`. The definition is written as
   decisions, not keywords, and says where border cases go: choosing, modelling, querying or scaling data is
   performance; access, auditing, backup or administering a database server is security (`router_data/groups.py`).
   `clear` is false when both groups matter about equally. A stamp refuses to mix labels made under different
   definitions. Of 24,175 collected questions, 24,152 were labeled (23 calls failed) in 17 minutes for $2.78
   (`docs/ROUTER_PIPELINE.md`).
3. **Build** (`build.py`): join the labels, the bug reports (debugging), everyday prompts (none) and the model's own
   answers; hold out one prompt in ten by a hash of its key.
4. **Fit the router** (`mosv.train --router-only --router-data`).

Two later additions:

- **Quality scoring** (`router_data/score.py`): for the *answer* prompts, not the router, Haiku scores each clearly
  labeled candidate 1-5 on situation, detail and trade-off. A question qualifies with a specific situation of the
  asker's own (4+) and 12 of 15 points. Plain how-to and definition questions fit no habit, so a model told the rules
  cannot show them. `router_data/prompts.py` then takes test prompts only from the router's held-out side. This step
  came after the Coder model: its answer prompts were not scored (`router_data/write_answers.py` picks by label,
  source and split only).
- **WildChat** (`router_data/wildchat.py`): real first messages from WildChat (English, non-toxic, 5 words to 3,000
  characters), sorted by Haiku into the classes. The reason, from the code: several topic data sets are one template
  ("Teach X to a Primary N student"), so a router trained on them alone learns the template, not the topic.
  WildChat's security and performance labels are left out: in a spot check they were noisy and included harmful
  requests. It joins only the all-topics router (`build.py`, `--all-topics`); the Coder router did not use it.

## 6. Results

### 6.1 Direct training reproduces a released model

On 2026-12-01 the experts of MoSV-Qwen3-4B v6.0.1 were retrained with the direct trainer on the released model's 387
saved answers, reusing its router. All 5,898,240 expert numbers came out identical to the released ones, in 13.2
minutes (`docs/MAINTAINER.md`). The run's log matches the released numbers:

| Measure | Value | Source |
|---|---|---|
| Rows | 174 debugging + 213 system design; 357 train, 30 held out | local log `checkpoints/qwen4b/vectors_direct/log.jsonl` |
| Held-out loss, plain model | 1.0935 | same |
| Held-out loss, plain model told the rules | 0.4422 | same |
| Held-out loss with experts, step 25 / 50 / 69 | 0.4824 / 0.4715 / 0.4664 | same |
| gap_closed at step 69 | 0.963 | same |
| Peak memory, time per step | 10.13 GB, 10.7 s mean | same |
| Released model card | 1.094 → 0.466 (told 0.442), 69 steps, 14 min | `release/MoSV-Qwen3-4B-v6.0.1/README.md` |

The bit-for-bit comparison itself was not rerun for this paper.

Many experts in one run were also tested: 8 experts (debugging and 7 system-design branches), 282 answers, 10.4 GB
peak; every held-out topic's loss fell, and the build answered in llama.cpp (`docs/MAINTAINER.md`).

### 6.2 Router: why six branches failed and two groups worked

The first plan split system design into six branches (databases, security, performance, reliability and events,
services and APIs, cloud operations), each with its own habits (`docs/history/SYSTEM_DESIGN_BRANCHES.md`).

| Finding | Number | Source |
|---|---|---|
| Items labeled into branches by Haiku | 3,630 of 3,630 | `docs/history/SYSTEM_DESIGN_BRANCHES.md` |
| Same main branch when 200 items were labeled twice | 91.5 % | same |
| Same second branch | 76.5 % | same |
| Items that got a second branch | 92 % | same |
| Router, six branches, unseen tokens right | 61-63 % | `docs/ROUTER_PIPELINE.md`, `router_data/groups.py` |
| More data for the six: 100 → 900 prompts per branch | +6 to 8 points | `docs/ROUTER_PIPELINE.md` |
| Early small test, six branches | 21-75 % of tokens | `docs/MAINTAINER.md` |
| Router, two groups | 86-87 % | `docs/ROUTER_PIPELINE.md` |

The reading: 92 % of questions belonged to a second branch too, so the branches overlap. A token-level linear router
cannot separate classes that a labeler cannot keep apart, and more data did not fix it. The six were merged into
performance and security, with border rules written into the labeling prompt.

The Coder router (`router_v1`): 36,458 texts in four classes, 4,137 held out, 1,126 seconds (local log
`checkpoints/qwen4b/router_v1/log.jsonl`). Share of held-out tokens sent to the right expert:

| Layer | Part | none | debugging | performance | security |
|---|---|---|---|---|---|
| 9 | prompts | 99.3 % | 97.5 % | 86.5 % | 86.7 % |
| 18 | prompts | 99.5 % | 97.7 % | 87.0 % | 88.0 % |
| 27 | prompts | 99.4 % | 97.4 % | 82.9 % | 89.4 % |
| 9 | answers | 99.5 % | 99.5 % | 96.2 % | 62.4 % |
| 18 | answers | 99.9 % | 99.8 % | 95.4 % | 65.1 % |
| 27 | answers | 99.7 % | 99.6 % | 94.2 % | 66.6 % |

The security answer figures rest on only 8 held-out answers (`docs/ROUTER_PIPELINE.md`).

For comparison, the v6.0.1 routers: Qwen3-4B 98.0 / 98.8 / 98.2 % (`release/MoSV-Qwen3-4B-v6.0.1/README.md`);
Gemma 4 12B 83 / 97 / 97 % (`paper/archive/paper_v6_0_1.md`). Those had fewer, more distinct classes and much less data.

### 6.3 MoSV-Qwen3-4B-Coder

**Data.** 350 answers (local log `checkpoints/qwen4b/experts3/log.jsonl`; `release/MoSV-Qwen3-4B-Coder/README.md`):

| Topic | Answers | Where from | Quality-checked before training |
|---|---|---|---|
| debugging | 174 | the checked answers of MoSV-Qwen3-4B v6.0.1 | yes (v6.0.1 keep rule) |
| performance | 81 | Qwen3-4B told the rules, kept if finished | no |
| security | 95 | same | no |

**Training.** The `router_v1` router reused; 316 answers train, 34 held out; 60 steps; best step 50; 10.19 GB peak,
10.8 s per step on one RX 9070 XT (local log `checkpoints/qwen4b/experts3/log.jsonl`; the model card says 11 min and
10.2 GB).

| Held-out loss per answer token | All | debugging | performance | security |
|---|---|---|---|---|
| Plain model | 1.2049 | 1.0903 | 1.2226 | 1.2756 |
| Step 25 | 0.5476 | 0.4425 | 0.5892 | 0.5810 |
| **Step 50 (released)** | **0.5187** | 0.4394 | 0.5349 | 0.5633 |
| Step 60 | 0.5230 | 0.4390 | 0.5394 | 0.5698 |
| Plain model told the rules | 0.4332 | not logged | not logged | not logged |

gap_closed: 0.852 at step 25, 0.889 at step 50, 0.884 at step 60. During training 1-3 % of training tokens went to
"none" (same log).

**Test.** 120 prompts no router or expert trained on, 40 per topic, plain prompts, the Q8_0 GGUFs in llama.cpp with
Qwen's sampling (temperature 0.7, top_k 20, top_p 0.8, min_p 0), each answer judged alone by Haiku with four checks
and one guard (`release/MoSV-Qwen3-4B-Coder/README.md`). Performance and security test prompts come from the router's
held-out side; debugging test prompts are the first 40 bug reports of the debugging dev split
(`router_data/eval_answers.py`): never trained on, but a dev split of earlier runs, not a locked test.

| Topic | Behavior, base → MoSV | Better / worse / same | Guard, base → MoSV | Mean tokens | Cut at 2,048 tokens |
|---|---|---|---|---|---|
| debugging (40) | 0.09 → **0.59** | 39 / 0 / 1 | 0.98 → 1.00 | 1,533 → 912 | 0 → 0 |
| performance (40) | 0.21 → **0.48** | 26 / 2 / 12 | 0.50 → 0.63 | 1,544 → 1,488 | 10 → 1 |
| security (40) | 0.34 → **0.78** | 29 / 2 / 9 | 0.70 → 0.75 | 1,538 → 1,431 | 9 → 1 |

Scores are rounded half up (performance behavior is 0.475, its guard 0.625, the base debugging guard 0.975).
Source: `results/coder_qwen3_4b.json`, `docs/ROUTER_PIPELINE.md`, `release/MoSV-Qwen3-4B-Coder/README.md`.

**Limits of this result.** No locked test: the 300-prompt locked test of the earlier models was not run. One judging
round. Untrained topics were not compared with the plain model, so leakage onto other requests is not measured for
this model. The checks ask for habits, not whether facts are right.

### 6.4 Per check, and why performance is weakest

Recomputed from the verdict files (local, `data_review/qwen4b/groups_eval/base_checks.jsonl` and
`experts3_checks.jsonl`, 40 prompts per topic). Base → MoSV:

| Topic | Check | Base | MoSV |
|---|---|---|---|
| debugging | b1 separates what the report states from guesses | 0.00 | 0.43 |
| debugging | b2 states no name as fact that is not in the report | 0.00 | 0.05 |
| debugging | b3 ties each cause to a clue | 0.30 | 0.90 |
| debugging | b4 says how to confirm a cause | 0.08 | 0.98 |
| performance | b1 names what limits the system first, tied to a fact | 0.00 | 0.15 |
| performance | b2 names concrete tables, keys, calls or messages | 0.68 | 0.75 |
| performance | b3 says which data must stay correct and what keeps it so | 0.03 | 0.23 |
| performance | b4 says what to measure, or what it costs | 0.15 | 0.78 |
| security | b1 names who could misuse it and what they reach | 0.53 | 0.95 |
| security | b2 names the component that enforces the main check | 0.18 | 0.50 |
| security | b3 limits access, or says how a change is rolled out and undone | 0.25 | 0.70 |
| security | b4 names what stays exposed, or a warning signal | 0.40 | 0.95 |

The same checks were later run on the 350 **training** answers (local, `data_review/qwen4b/groups_eval/train_checks.jsonl`):

| Topic | b1 | b2 | b3 | b4 | guard |
|---|---|---|---|---|---|
| debugging (174) | 0.75 | 0.19 | 0.95 | 1.00 | 1.00 |
| performance (81) | 0.65 | 0.94 | 0.69 | 1.00 | 0.83 |
| security (95) | 1.00 | 0.66 | 0.96 | 1.00 | 0.89 |

This lines up with what the experts learned. Habits present in nearly all training answers were learned well
(performance b4, security b1 and b4, debugging b3 and b4). Habits present in only about two thirds were learned
weakly (performance b1 and b3, security b2). Debugging b2, invented names, was rare even in the checked training
answers (0.19) and stayed near zero after training (0.05). The model card names two causes for performance: its
training answers were not checked, and some of its questions do not fit those habits (a how-to question has no
"what limits it first"). The quality scoring step (section 5) was added to address the second.

Two more points from the base model's side: performance had the lowest base guard (0.50) and the most cut answers
(10 of 40), so it was the hardest topic for the plain model too.

### 6.5 The earlier released models, for comparison

Same family of measures, but different test sets, so the numbers do not compare across models.

| Model, topic | Test prompts | Behavior, base → MoSV | MoSV better / worse / same | Correctness | Tokens | Source |
|---|---|---|---|---|---|---|
| Qwen3-4B v6.0.1, debugging | 43 | 0.11 → 0.63 | 41 / 0 / 2 | 1.00 → 1.00 | 1,438 → 839 | `release/MoSV-Qwen3-4B-v6.0.1/README.md` |
| Qwen3-4B v6.0.1, system design | 60 | 0.41 → 0.68 | 43 / 8 / 9 | 0.70 → 0.78 | 1,772 → 1,042 | same |
| Qwen3-4B v6.0.1, four untrained topics | 43 each | changes −0.06 to +0.05 | explanation 5 / 12 / 26, teaching 10 / 10 / 23, story 14 / 10 / 19, email 9 / 16 / 18 | | | same |
| Gemma 4 12B v6.0.1, teaching | 43 | 0.58 → 0.97 | 41 / 0 / 2 | 0.95 → 0.91 | 986 → 325 | `release/MoSV-Gemma-4-12B-v6.0.1/README.md` |
| Gemma 4 12B v6.0.1, debugging | 43 | 0.17 → 0.44 | 29 / 2 / 12 | 0.98 → 0.95 | 828 → 544 | same |
| Gemma 4 12B v6.0.1, story | 43 | 0.73 → 0.81 | 17 / 7 / 19 | 1.00 → 1.00 | 860 → 711 | same |
| Gemma 4 12B v6.0.1, engineering (untrained) | 42 | 0.77 → 0.71 | 7 / 16 / 19 | 0.69 → 0.79 | 785 → 765 | same |

Better / worse / same: the number of prompts where the MoSV answer passes more, fewer or the same number of behavior
checks as the base answer to the same prompt. Result files: `results/qwen4b_eval_test_qwen_sd_dbg_steer_0069.json`,
`results/v6_0_1_eval_test_gemma_v601_steer_0100.json` (their `trained_wins_pct` field counts a tie as half a win and
is not used here).

Both used locked tests set aside before training. Gemma v6.0.1 speed on one RX 9070 XT, base → MoSV: generation
58.1 → 60.0 tok/s (within noise); time per answer 13.8 → 9.6 s on 10 prompts, because answers are shorter. Inside
llama.cpp its experts change the top next token on 22-33 % of positions of trained topics and 0-2 % of untrained
ones (same source).

### 6.6 Gemma 4 12B on its packed 4-bit GGUF

Measured on one RX 9070 XT (`docs/QUICKSTART.md`):

| Measure | Value |
|---|---|
| Base file | Google's QAT Q4_0 GGUF, 7.0 GB |
| PyTorch with the packed file vs llama.cpp with the same file: same next word | 97.8 % of 640 words |
| One training step, 16 answers | 14-21 s at 10.7-11.3 GB |
| For comparison: Qwen3-4B in bf16 | about 11 s, 10.2 GB |
| Earlier route (NF4 learner, Q4_K_M sampler): same top token | 90 % (`docs/history/TRAINING_BIBLE.md`) |

What 97.8 % means: the learner now trains on the weights that ship, instead of a second 4-bit rounding of them. The
remaining 2.2 % is not explained in the sources; differences in arithmetic order and bf16 rounding are the likely
cause, but this was not measured. No Gemma experts have been trained this way yet beyond a 7-step smoke run, so
whether the closer match gives better experts is **not measured**.

### 6.7 The small example, from a clean clone

`docs/QUICKSTART.md`, 2026-12-02, Qwen3-4B, training on one card, about 6 minutes in all, two example topics with 6
test prompts each:

| Step | Result |
|---|---|
| make_answers `--check` | 56 written in 2 min, 54 kept |
| train | router 15 s; 12 steps; held-out loss 0.867 → 0.415 (told 0.287) |
| build | 4.30 GB |
| compare, study plans | habits 0.50 → 1.00, guard 1.0 → 1.0, tokens 1,167 → 970 |
| compare, cooking | habits 0.75 → 0.75, guard 1.0 → 1.0, tokens 894 → 542 |

Cooking did not improve: the base model already showed most of those habits, so there was little to teach. Six
prompts per topic only show that the steps run.

## 7. Lessons

1. **Supervised beats RL once the model is strong.** RL needs a reward that repeats and answers that differ. On Gemma
   neither held (section 3.1). Supervised training on the model's own told answers needs neither, and its held-out
   loss gives a judge-free measure of progress.
2. **The training answers decide what is learned.** The per-check tables in section 6.4 track the share of training
   answers that showed each habit. Check the answers before training, not only after.
3. **A habit must fit every prompt of its topic.** Performance questions that are really how-to questions cannot show
   "what limits it first", so the habit is diluted.
4. **Topics must be separable at the token level.** Six overlapping branches gave 61-63 % routing; two clear groups
   gave 86-87 %. More data did not close that gap.
5. **Read whole answers for routing.** Sampling positions over the whole answer instead of its first 96 tokens took
   routing from 95-97 % to over 99 % on distinct topics.
6. **Hold out by prompt.** Copies of one prompt on both sides once made a check read 78-84 % when it was about 50 %
   (`docs/ROUTER_PIPELINE.md`).
7. **Measure the room first.** A topic the base model already does well (cooking 0.75; Gemma story 0.73) has little
   to gain.
8. **Train on what ships.** Same template as llama.cpp, same layout as the GGUF, and now the same packed weights.
9. **Shorter answers come with the habits.** Trained topics answered with fewer tokens in every released model
   (Coder debugging 1,533 → 912; Gemma teaching 986 → 325). Length was never rewarded. Token speed was measured
   only on Gemma v6.0.1 (unchanged); it was not measured on the Coder.

## 8. Limits

- **One judge.** Every behavior number is Claude Haiku's, yes/no per check. A second judge model was never used.
  Whether people prefer the answers was not measured.
- **Habits, not facts.** The checks do not test whether an answer is correct; the guards test only soundness in
  broad terms.
- **Small test sets.** 40 prompts per topic for the Coder, 43-60 for the v6.0.1 models. One prompt moves a 43-prompt
  score by 0.023 (`release/MoSV-Qwen3-4B-v6.0.1/README.md`).
- **The Coder has no locked test,** one judging round, unchecked performance and security training answers, and no
  measurement on untrained topics.
- **Leakage onto untrained topics is real.** Gemma v6.0.1 engineering fell 0.77 → 0.71; the likely cause is code
  tokens routed to the debugging expert (`release/MoSV-Gemma-4-12B-v6.0.1/README.md`).
- **Templated topic data.** Several topic data sets follow one template, so a router can learn the template instead
  of the topic. WildChat was added for this; its effect is not measured yet.
- **Gate verdicts near the thresholds are not stable.** Between two 60-prompt runs with unchanged rules, explanation
  flipped from train to skip and engineering the other way (`docs/history/TRAINING_BIBLE.md`, section 12).
- **AMD only.** Built and tested on two RX 9070 XT cards, ROCm PyTorch on native Windows, llama.cpp with Vulkan.
  NVIDIA and Linux are not tested (`README.md`).
- **Two base models.** Only Qwen3-4B and Gemma 4 12B are tested; other sizes of those families can be configured but
  are not tested (`docs/QUICKSTART.md`).
- **English only. Research only.** Not for production use, and not for security decisions.
- **Not measured:** knowledge retention on general tasks, very large models, exact-answer equality on everyday
  prompts after training.

## 9. Status

- **Released:** MoSV-Qwen3-4B-Coder (2026-12-02), MoSV-Qwen3-4B v6.0.1, MoSV-Gemma-4-12B v6.0.1, and the earlier v3,
  v4 and v5 models.
- **In progress: a Gemma 4 12B model with these experts**, trained on Google's Q4_0 GGUF with the packed loader.
  - **Router classes.** Its router trains on 8 classes: none, debugging, performance, security, story,
    explanation, professional_email, teaching. This is the all-topics option, `router_data/build.py --all-topics`
    (`router_data/groups.py`, `ALL_CLASSES`).
  - **WildChat prompts.** Real-user prompts from WildChat (allenai/WildChat-1M, ODC-BY) are added, sorted by Haiku
    into the classes, for the topics whose data follows one template (`router_data/wildchat.py`). WildChat's
    security and performance labels are not used.
  - **Other parts of the pipeline.** Design prompts get quality scores, and test prompts come from the router's
    held-out side.
  - **Router memory.** Hidden states stream through disk (section 4.4), because this router's data no longer fits
    in RAM.
  - **What exists so far.** A 7-step smoke run and router runs that have started. There are **no results** for
    this model yet, and none are reported here.
- **Open:** a locked test for the Coder; a second judge; checking performance and security answers before
  training; measuring untrained topics on the Coder; a run on NVIDIA.

## 10. Reproduce

Settings in `mosv.toml` (copy `mosv.example.toml`); the model is chosen with `MOSV_MODEL` (`qwen4b`, `gemma12b`,
`gemma`). Small example, about 6 minutes on one card (`docs/QUICKSTART.md`):

```
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
python -m mosv.build        --run my_first --out data/my_model.gguf
python -m mosv.compare      --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

The Coder, end to end (`docs/ROUTER_PIPELINE.md`; parts of its data are private research data):

```
python -m router_data.fetch
python -m router_data.collect
python -m router_data.label
python -m router_data.build
python -m mosv.train --run router_v1 --router-only --router-data data_review/router_data
python -m router_data.write_answers --per-group 100
python -m router_data.eval_answers --card Vulkan0
python -m mosv.train --run NAME --data data_review/qwen4b/groups_train.jsonl --reuse-router checkpoints/qwen4b/router_v1/router.pt
```

Tests: `python -m pytest` (no GPU needed), in `tests/`.

## References

- T. H. S. Meral, K. Oktay, A. Helbling, A. Kara, D. H. Chau, P. Yanardag. *RL Post-Training in Diffusion
  Transformers Is Activation Steering.* arXiv:2611.26627.
- Qwen3-4B-Instruct-2507 (Apache-2.0); Gemma 4 12B (Apache-2.0).
- WildChat (allenai/WildChat-1M, ODC-BY); Stack Exchange data (CC BY-SA).
- Earlier MoSV write-ups: [paper.md](archive/paper.md), [paper_v4.md](archive/paper_v4.md), [paper_v6_0_1.md](archive/paper_v6_0_1.md).
