# MoSV: Mixture of Steering Vectors

**A method, and the code for it, to teach a language model new habits without changing the model.** Small experts, one per
topic, are added next to three of its layers; a router decides for every token which expert acts, or none. You write down
the habits, the model's own answers become the training data, and the result is one GGUF file: the model format of
llama.cpp, an open-source program that runs models on your own machine.

**[Make your own model](docs/QUICKSTART.md)** · [How it works](#how-it-works) · [Results so far](#results-so-far) ·
[Paper](paper/mosv.md) · [Hugging Face collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb)

> [!WARNING]
> **Experimental.** MoSV is a research project, not a product. The models are tested only on the prompts described
> here, judged by one model (Claude Haiku), in English. Do not use them in production or for anything that matters.

> [!NOTE]
> **Built and tested on AMD only:** two RX 9070 XT cards on native Windows. Training uses PyTorch with ROCm (AMD's GPU
> software for PyTorch); answers are written by llama.cpp built with Vulkan (a GPU interface that works on AMD, NVIDIA and
> Intel cards). **NVIDIA and Linux are not tested.** It should need a CUDA build of PyTorch and of llama.cpp and
> `cards = ["CUDA0"]` in `mosv.toml`; you may have to change some code. A pull request is welcome.

**What was tested to run the models:** `llama-server`, the server program of llama.cpp, from one local Windows Vulkan
build of a llama.cpp fork. The files use llama.cpp's `hy_v3` (Qwen3) and `gemma4` (Gemma 4) architectures, so other
llama.cpp builds that have them should load the files: not tested. LM Studio (a desktop app that runs GGUF files) was
tested on Windows with Qwen3 `hy_v3` files (v4 and `MoSV-Qwen3-4B-Writing`).

## What is in this repo

| You want to | Use |
|---|---|
| understand the idea | [How it works](#how-it-works), then [the paper](paper/mosv.md) |
| make a model with your own topics | [docs/QUICKSTART.md](docs/QUICKSTART.md): 11 steps, with a small example to run first |
| train a router on a lot of data | [docs/ROUTER_PIPELINE.md](docs/ROUTER_PIPELINE.md) |
| see the measured numbers | [Results so far](#results-so-far), [results/](results/README.md), the model cards in [release/](release/README.md) |
| see how the earlier models were made | [docs/history/](docs/history/README.md) |

The road:

```
topics.toml + prompts -> gate -> make_answers -> train (router, then experts) -> tune the router -> build -> compare -> your GGUF
```

The same road as commands. They run **after the setup in [docs/QUICKSTART.md](docs/QUICKSTART.md)** (steps 1-4: PyTorch,
`llama-server`, the model files, `mosv.toml`, and an Anthropic API key for the gate and `--check`). PowerShell, the
tested shell:

```powershell
$env:MOSV_MODEL = "qwen4b"                    # picks the base model, here Qwen3-4B. bash: export MOSV_MODEL=qwen4b
Copy-Item examples/topics.toml topics.toml    # the example's two topics. bash: cp
python -m mosv.gate         --prompts examples/prompts_train.jsonl --out data/answers_gate
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl --tune-router
python -m mosv.build        --run my_first --checkpoint steer_tuned.pt --out data/my_model.gguf
python -m mosv.compare      --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

- `mosv.gate`: prints `PASS` or `FAIL` per topic. It only reports: use it to try rules. `mosv.make_answers --check`
  runs the same gate itself and writes no training answers for a topic that fails.
- `--check`: Claude Haiku answers each topic's yes/no questions about every answer. Without it nothing is judged.
- `--none FILE`: everyday prompts of any kind. The router learns to send them to no expert.
- `--tune-router`: optional. Without it, build with `python -m mosv.build --run my_first --out data/my_model.gguf`.
- The gate and the tune were not run on the example files: the recorded example run is older than both
  ([docs/QUICKSTART.md](docs/QUICKSTART.md#example-run)).

## How it works

The same structure works for any set of topics. The two pictures show it for the two current models and their seven
topics: where the new parts sit in the model, and what happens to one token inside an expert layer.

![Where MoSV sits: three layers of the frozen base model get a router and seven experts](paper/figures/d1_where.png)

*Where MoSV sits. Three layers get a router and one expert per topic; every other weight is the base model's, unchanged.*

![Inside one expert layer, for one token: the layer's own MLP plus the one expert the router picks](paper/figures/d2_expert_layer.png)

*Inside one expert layer, for one token: the layer's own MLP and the one expert the router picks are added. Both
pictures are drawn by [`paper/make_figures.py`](paper/make_figures.py) from what the code does; the
[paper](paper/mosv.md) has three more.*

| Part | What it is | What it does |
|---|---|---|
| **Base model** | a model the code supports: today Qwen3-4B and Gemma 4 12B | stays frozen: none of its weights are trained |
| **Expert**, one per topic | a small gated network at each of three layers (Qwen: 9, 18, 27; Gemma: 12, 24, 36). In Qwen: 3 matrices of 128 x 2,560 per layer, 2.9 million numbers per topic, about 6 MB | computes a **steering vector** from the current token and adds it to the output of that layer's MLP (Gemma rescales both before adding; Qwen bounds each expert's matrix norms during training so long runs cannot overpower the layer's MLP, [F-13](docs/LOCKED_FIXES.md)). It teaches *how to answer*, not new facts |
| **Router** | one linear layer at each of the three layers | at each layer, picks exactly one expert for each token. "none" adds zero, so tokens sent there pass through as in the plain model |

**Every token is routed again at each of the three layers,** so the expert can change between layers of one pass. The
second and third layer read states that the experts before them have already changed. That is why training ends with a
router tune (step 6 [below](#how-a-model-is-trained)): those two routers are fitted again while the trained experts act.

**Where the name comes from.** The first versions (v1-v3) added one fixed vector per topic. The experts replace that fixed
vector with one computed for each token; "mixture" is the router choosing among them.

### Example: MoSV-Qwen3-4B-Coder

This model has three topics: **debugging**, **performance** and **security**. Someone writes:

> *"After updating to 2.3, the app closes when I open a large file. Log: OutOfMemoryError."*

1. **Router:** most tokens of this text look like a bug report, so it picks the `debugging` expert. For "write me a birthday
   message" it picks `none`.
2. **Expert:** for every token sent to it, it adds a vector that pushes the answer toward the debugging habits.
3. **Answer:** instead of one confident guess, the model is pushed to name the clue (large file, `OutOfMemoryError`, since 2.3),
   tie each possible cause to it, and say how to confirm it, such as "open the same file in 2.2 and compare memory".

*This shows the idea; it is not a real output. The habits are learned partly, not always: on 40 held-out bug reports the base
model passed 0.09 of the debugging checks and this model 0.59 ([Earlier models](#earlier-models)).*

## How a model is trained

| Step | What happens | Command |
|---|---|---|
| 1. Write the habits | each topic gets a short list of rules, such as "say how to confirm each cause", and yes/no checks for them | `topics.toml` |
| 2. Check the rules (the gate) | on some training questions the base model answers twice, plain and told the rules, and Claude Haiku judges both. A topic passes when the habits rise by at least 0.10, the guard falls by at most 0.05, and no group of prompts loses the guard | `mosv.gate` to try rules; it also runs inside `mosv.make_answers --check` |
| 3. Make the answers | the **same base model** answers real questions while it is told the rules. With `--check` the gate runs first, and a topic whose rules fail gets no training answers. Answers that did not finish are dropped; with `--check`, also answers that do not show the habits | `mosv.make_answers` |
| 4. Train the router | a linear layer per expert layer learns from labeled texts, the run's own training answers among them, which topic their tokens belong to. Prompt and answer tokens are class-balanced separately ([F-14](docs/LOCKED_FIXES.md)); states stream from disk or stay in RAM (`--router-in-ram`) | `mosv.train`, its step 1 |
| 5. Train the experts | **supervised**: the model sees the question **without** the rules and learns to give the answer it gave **with** them. All experts in one run, with weight decay (`--weight-decay 0.01`) and per-expert Frobenius norm bounds on Qwen3 ([F-13](docs/LOCKED_FIXES.md)) | `mosv.train`, its step 2 |
| 6. Tune the router | the routers of the second and third expert layer are fitted again, one at a time, while the trained experts act. A layer keeps its earlier router when that one routes held-out texts as well or better | `mosv.train --tune-router`, its step 3 |
| 7. Build | the base GGUF plus the router and the experts become one GGUF | `mosv.build` |
| 8. Compare | held-out questions, plain prompts, base model and your model side by side | `mosv.compare` |

In short: the model is told how to behave, its usable answers are kept, and the experts learn to behave that way without
being told.

- **Why the gate:** the experts copy the told answers, so what the rules cost there, the trained model costs too
  ([docs/LOCKED_FIXES.md](docs/LOCKED_FIXES.md) F-10 and F-12). Keeping only told answers that pass the guard does
  not remove that cost: the model learns the style and uses it on every prompt.
  - `mosv.make_answers --check` runs the gate by default. A topic whose rules fail gets no training answers.
    `--no-gate` skips it.
  - A prompt may carry a `"group"` (its source or form). Groups are gated apart, because an average over different
    kinds of prompts can hide a loss.
  - `mosv.gate` alone only reports: it is for trying rules. `mosv.compare --check` prints `GUARD FELL on <topic>`
    when a model passes the guard clearly less often than its base.
  - The released models were trained before the gate existed.
- **What the tune gained so far:** little. Measured on two Qwen3-4B runs and one Gemma 4 12B run. In the two final
  runs each tuned layer routed under 1 point more of the held-out tokens right (mean over the classes; Gemma's layer
  24 kept its earlier router), and the test counts moved within the noise: Qwen 223 / 9 / 54 before and 218 / 9 / 59
  after, Gemma 186 / 29 / 71 and 186 / 20 / 80, better / worse / same of 286 prompts
  ([numbers](docs/ROUTER_PIPELINE.md#the-router-tune-step-8)). It is optional insurance, not a measured gain, and it
  takes time: 3,206 s on Qwen3-4B and 9,678 s on Gemma, more than the experts' training itself (about 1,167 s and
  4,620 s: steps times the median step time in the result files).
- `python -m mosv.summary` writes one result file per trained model: numbers only, no prompts and no answers.

**No reinforcement learning (RL) in the current method.** v1-v3, v5 and v6.0 used RL; v4 was distilled from v3's vectors.
v6.0, RL on Gemma 4 12B, gave no gain, and v6.0.1 replaced it with the supervised training above
([history](docs/history/README.md)).

## Results so far

Three groups of numbers: the **two 7-topic benchmark models** published 2026-12-02, **`MoSV-Qwen3-4B-Writing`** (7
creative-writing topics trained on 44,718 pairs, published 2026-12-06), and the **three earlier models** made with
earlier versions of the method.

### The two current models

Trained, tested and published 2026-12-02: same method, same data pools (one exception, for the training prompts of
debugging, story and teaching: [paper](paper/mosv.md), section 3.2), same 286 test prompts, seven topics each
(debugging, explanation, performance, professional email, security, story, teaching). **On Hugging Face:**
[mhndayesh/MoSV-Qwen3-4B](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B) and
[mhndayesh/MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B), both in the
[MoSV collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb).

MoSV-Gemma-4-12B (new: Google's QAT Q4_0 file, seven topics) is not MoSV-Gemma-4-12B-v6.0.1 (older: Q4_K_M, three
topics; under [Earlier models](#earlier-models)).

| | [MoSV-Qwen3-4B](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B) (7 topics) | [MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B) (7 topics) |
|---|---|---|
| Base file | Qwen3-4B-Instruct-2507, Q8_0 | Gemma 4 12B, Google's own 4-bit file (QAT, Q4_0) |
| Expert layers | 9, 18, 27 | 12, 24, 36 |
| Training answers | 933: 833 trained on, 100 held out | 1,282: 1,146 trained on, 136 held out |
| Numbers | [results/mosv_qwen3_4b.json](results/mosv_qwen3_4b.json) | [results/mosv_gemma4_12b.json](results/mosv_gemma4_12b.json) |
| Model card | [release/MoSV-Qwen3-4B](release/MoSV-Qwen3-4B/README.md) | [release/MoSV-Gemma-4-12B](release/MoSV-Gemma-4-12B/README.md) |

**The test.** 286 held-out prompts, plain: no rules told. The base model and the MoSV model answer each prompt in
llama.cpp with the base model's recommended sampling, at most 2,048 new tokens. Claude Haiku judges each answer alone,
once, with the topic's four yes/no habit checks and one guard. The tables show each model's **final test**: the
checkpoint after the router tune (`test_after_router_tune` in the result file).

**MoSV-Qwen3-4B (7 topics)**, base → model:

| Topic | Prompts | Habits | Better / worse / same | Guard passes | Mean tokens |
|---|---|---|---|---|---|
| debugging | 40 | 0.10 → 0.49 | 36 / 0 / 4 | 40 → 40 | 1,366 → 949 |
| explanation | 43 | 0.27 → 0.70 | 38 / 0 / 5 | 26 → 24 | 718 → 213 |
| performance | 40 | 0.41 → 0.88 | 34 / 2 / 4 | 19 → 26 | 1,790 → 1,406 |
| professional email | 43 | 0.48 → 0.85 | 37 / 1 / 5 | 41 → 40 | 450 → 285 |
| security | 34 | 0.46 → 0.87 | 27 / 0 / 7 | 24 → 30 | 1,791 → 1,639 |
| story | 43 | 0.33 → 0.53 | 25 / 4 / 14 | 37 → 38 | 1,049 → 789 |
| teaching | 43 | 0.83 → 0.98 | 21 / 2 / 20 | 19 → 29 | 936 → 297 |
| **All** | 286 | | 218 / 9 / 59 | 206 → 227 | |

**MoSV-Gemma-4-12B (7 topics)**, base → model:

| Topic | Prompts | Habits | Better / worse / same | Guard passes | Mean tokens |
|---|---|---|---|---|---|
| debugging | 40 | 0.17 → 0.61 | 34 / 0 / 6 | 37 → 40 | 838 → 482 |
| explanation | 43 | 0.38 → 0.52 | 22 / 6 / 15 | 32 → 31 | 776 → 239 |
| performance | 40 | 0.46 → 0.71 | 30 / 2 / 8 | 30 → 24 | 1,057 → 614 |
| professional email | 43 | 0.63 → 0.81 | 25 / 6 / 12 | 42 → 34 | 301 → 159 |
| security | 34 | 0.54 → 0.71 | 17 / 3 / 14 | 34 → 33 | 1,015 → 707 |
| story | 43 | 0.71 → 0.82 | 21 / 3 / 19 | 41 → 40 | 899 → 665 |
| teaching | 43 | 0.63 → 0.99 | 37 / 0 / 6 | 36 → 39 | 983 → 275 |
| **All** | 286 | | 186 / 20 / 80 | 252 → 241 | |

- **Habits:** the share of the topic's four checks that an answer passes, averaged over the prompts. Rounded half up to
  two decimals.
- **Better / worse / same:** the number of prompts where the MoSV answer passes more, fewer or as many habit checks as
  the base answer to the same prompt.
- **Guard passes:** the number of answers that pass the topic's one guard question (the stored share times the prompts).
- **Answers that did not finish** (cut at 2,048 tokens or stopped for looping), base → model: Qwen 27 → 5, Gemma 1 → 0.
  Gemma's one base answer is neither cut nor a loop: it has no finish reason and stops at 1,437 characters.
- **Before the router tune** (the same experts with the routers as first fitted; `test` in the result files),
  better / worse / same and guard passes: Qwen 223 / 9 / 54 and 206 → 227; Gemma 186 / 29 / 71 and 252 → 231.

![Habit score per topic, base model and model with MoSV experts, for both current models](paper/figures/f1_habits.png)

*Habits: the share of the topic's four habit checks passed, base model and the same model with MoSV experts (final test).*

![Guard passes per topic, base model and model with MoSV experts, for both current models](paper/figures/f3_guard.png)

*Guard: the share of answers that pass the topic's guard question, with the counts beside each row (final test).
Both charts are made by [`paper/make_figures.py`](paper/make_figures.py) from the two result files.*

**Read this with care**

1. **Held out, not new.** No test prompt was used to train an expert or to fit a router. But the test prompts come from
   the same data sets and templates as the training prompts. The email prompts all follow one synthetic template. The 40
   debugging prompts are a dev split of the earlier models. The story, teaching, explanation and email prompts are the
   locked test of the earlier models, so they were used before.
2. **One judge, one verdict per answer, no human reading.** The same judge and questions chose the training answers.
   Single verdicts are noisy. Each model was tested twice with the same experts, before and after the router tune, and
   single topics moved by up to 7 prompts in "better" and 9 in guard passes (Gemma security guard: 24, then 33 of 34).
   Read a difference of a few prompts on one topic as noise.
3. **The checks test the taught habits, not whether the facts are right.** The guard is a weak soundness check. On
   debugging nearly every answer passes it, base or model (Qwen 40 → 40, Gemma 37 → 40 of 40), so it says nothing there.
4. **Qwen's guard did not get worse overall** (206 → 227). That is not "soundness improved". Part of the rise comes
   from the length cap: 27 base answers did not finish against 5 of the model's, and an unfinished answer fails the
   guard more easily. Teaching is the only clear gain (19 → 29 of 43). Explanation is not above base (26 → 24 of 43).
5. **Gemma shows the habits more often but passes the guard less often than base Gemma:** 252 → 241 (231 before the
   tune). Professional email is the clearest loss, in both tests (42 → 34 of 43; 35 before the tune).
   - **The cause, found after publication:** the experts copy the answers the base model writes when it is told the
     rules, and for email those told answers already lose the guard. On the same 43 test prompts: 42 plain, 34 told,
     34 trained.
   - **The gate hid it by mixing two kinds of prompts.** On its 40 training prompts the email rules helped real-user
     requests (11 → 13 of 19) and hurt template requests (20 → 18 of 21): 31 → 31 mixed. All 43 test email prompts
     are template requests.
   - **All topics, guard passes plain / told / trained** on the 286 test prompts: Gemma 252 / 238 / 241, Qwen
     206 / 225 / 227. A diagnosis run after the test, on private files
     ([docs/LOCKED_FIXES.md](docs/LOCKED_FIXES.md) F-12, `TICKETS.md` T-006).
   - **The pipeline now stops such a topic before training:** `mosv.make_answers --check` runs the gate, with prompts
     of different kinds gated apart, and writes no training answers for a topic that fails. The two published models
     were trained before that.
   - On the same 40 training prompts per topic, telling base Gemma the rules also lowered the guard for security
     (37 → 34), explanation (30 → 25) and performance (31 → 27) (F-10).
   - **Performance on Gemma is not explained.** It lost 6 in the final test (30 → 24 of 40) and nothing before the
     tune (30 → 30). A second judging of the final answers gave 31 → 26. Base Gemma told the rules passes 31 on
     these prompts, so here the trained model is below its teacher.
6. **Some habits were not learned,** and the topic means hide it. Debugging "states no invented name as fact": Qwen
   0 → 2, Gemma 3 → 13 of 40. Explanation "one connected chain, no list": Qwen 0 → 7, Gemma 0 → 8 of 43. Qwen story
   "opens on something specific": 4 → 3 of 43. Gemma explanation "gives an example" fell: 39 → 24 of 43. The model
   cards have every habit.
7. **The router tune made no measurable difference** on either model: compare the "before" line with the tables.
8. **The final test is not a first look.** The same 286 prompts were used on earlier runs the same day: Qwen run
   `all7c` (218 / 6 / 62 better / worse / same, guard 228 of 286; after its router tune 228 / 3 / 55, guard 217) and
   Gemma run `g_all7` (159 / 42 / 85, guard 232 against 252 for the base). Then training answers were added for
   explanation and professional email (Qwen: 20 → 107 and 27 → 171; Gemma: 20 → 90 and 20 → 142) and the final runs
   were trained. On Qwen, step 75 of the final run (231 / 9 / 46, guard 216) and a trial with other email rules
   (224 / 4 / 58, guard 217) were tested too. Each shipped checkpoint is the one with the lowest held-out loss, and
   none was chosen by its test result. But the decision to add training data for two topics was made after test
   results had been seen (`notes` in the two result files).
9. **English only, one setup, research only.** Trained and run on the hardware and software named at the top of this
   page. What went wrong on the way and what fixed it: [docs/LOCKED_FIXES.md](docs/LOCKED_FIXES.md).

### MoSV-Qwen3-4B-Writing (7 creative-writing topics, 44.7k pairs, 2026-12-06)

The two 2026-12-02 models above trained on ~1,000 self-distilled answers (159 and 216 optimizer steps).
**[MoSV-Qwen3-4B-Writing](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Writing)**
([card](release/MoSV-Qwen3-4B-Writing/README.md), [numbers](results/writing_qwen3_4b.json), `TICKETS.md` T-007) scaled
joint Qwen3-4B training 53× to **44,718** newline-intact creative-writing pairs (**5,040** held out, **2,795** steps,
`val_ce` `2.7756 → 1.6820`). That scale test exposed two bugs that were invisible at 100–200 steps and are now fixed in
`mosv/`:

1. **Prompt-only `none` rows skewed answer routing ([F-14](docs/LOCKED_FIXES.md)).** With 44k+ prompt-only `none` rows and
   long creative answers, one pooled class weight sent held-out `none` *answer* tokens to `none` only 44.2 % of the time
   at layer 9. Weighting prompt tokens (`answer == 0`) and answer tokens (`answer == 1`) separately inside
   `mosv/router.py` — plus adding answered `none` controls and merging overlapping `general_story + story -> story` (8
   classes: `none`, `character`, `children`, `poetry`, `scifi`, `screenplay`, `story`, `worldbuilding`) — raised `none`
   answer accuracy to **97.5 / 99.6 / 99.5 %** across layers 9 / 18 / 27, with **87.9 %** three-layer agreement-and-right
   and **0** weak spots.
2. **Unbounded Qwen3 experts grew cubically on multi-thousand-step runs ([F-13](docs/LOCKED_FIXES.md)).** Unlike Gemma 4
   (which RMS-normalises each expert's output before `w2`), Qwen3's `hy_v3` layout adds `silu(x @ gate) * (x @ up) @ down`
   raw. Over 2,795 steps the per-expert product `||gate|| * ||up|| * ||down||` at layer 18 grew from ~950 (in `all7d`) to
   ~20,255 (21× larger), overpowering the layer's MLP, suppressing `<|im_end|>`, and causing 2 of 27 uncapped diagnostic
   prompts to loop. Scale-invariant per-expert Frobenius max-norm projection (`Steer.clamp_norms_` in
   `mosv/experts_qwen3.py`, wired after `opt.step()` in `mosv/train.py`) eliminated every loop with zero `llama.cpp`
   changes: **27 / 27 natural stops, 0 loops, 0 chat preambles** on `llama-server` Vulkan (matching plain Qwen3-4B's
   27 / 27 stops).

### Earlier models

Three earlier models are published. **All three were trained with earlier versions of the method**, so read them as what those
versions did, not as results of the current method.

<p align="center">
  <a href="https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb"><img src="docs/img/collection_card.svg" width="720" alt="MoSV collection on Hugging Face"></a>
</p>

| Model | Released | Base file | Made with | Test |
|---|---|---|---|---|
| [MoSV-Qwen3-4B-Coder](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Coder) | 2026-12-02 | Qwen3-4B-Instruct-2507, Q8_0 | the first run of the router pipeline: first version of the performance rules; performance and security answers not checked before training | 40 held-out prompts per topic; **not** a locked test |
| [MoSV-Qwen3-4B v6.0.1](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-v6.0.1) | 2026-12-01 | Qwen3-4B-Instruct-2507, Q8_0 | the v6.0.1 method: a headroom gate first; every training answer checked and kept only if it beat the plain answer | locked test: 43 debugging and 60 system-design prompts |
| [MoSV-Gemma-4-12B v6.0.1](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B-v6.0.1) | 2026-11-27 | Gemma 4 12B, Q4_K_M | the v6.0.1 method; trained on the full weights loaded in 4-bit, shipped as a Q4_K_M file | locked test: 43 prompts per topic |

Q8_0 and Q4_K_M are the 8-bit and 4-bit ways a GGUF stores the weights. A **locked test** is a set of prompts put aside
before any training and scored once.

| Model | Trained topic | Prompts | Behavior, base → MoSV | MoSV better / worse / same |
|---|---|---|---|---|
| Coder | debugging | 40 | 0.09 → 0.59 | 39 / 0 / 1 |
| Coder | performance | 40 | 0.21 → 0.48 | 26 / 2 / 12 |
| Coder | security | 40 | 0.34 → 0.78 | 29 / 2 / 9 |
| Qwen3-4B v6.0.1 | debugging | 43 | 0.11 → 0.63 | 41 / 0 / 2 |
| Qwen3-4B v6.0.1 | system design | 60 | 0.41 → 0.68 | 43 / 8 / 9 |
| Gemma 4 12B v6.0.1 | teaching | 43 | 0.58 → 0.97 | 41 / 0 / 2 |
| Gemma 4 12B v6.0.1 | debugging | 43 | 0.17 → 0.44 | 29 / 2 / 12 |
| Gemma 4 12B v6.0.1 | story | 43 | 0.73 → 0.81 | 17 / 7 / 19 |

- **Behavior** is what the tables above call "Habits", and better / worse / same is counted the same way. Plain
  prompts, no rules told. One judge (Claude Haiku), one judging round.
- **The checks test the taught habits, not whether the facts are right.**
- **Topics that were not trained moved too.** Example: Gemma 4 12B v6.0.1 on its 42 engineering prompts, 0.77 → 0.71,
  7 better / 16 worse / 19 same. The cards list every topic.
- Sources: [results/](results/README.md) (`coder_qwen3_4b.json`, `qwen4b_eval_test_qwen_sd_dbg_steer_0069.json`,
  `v6_0_1_eval_test_gemma_v601_steer_0100.json`) and the model cards, which also give the limits and how to run each
  model: [Coder](release/MoSV-Qwen3-4B-Coder/README.md) · [Qwen3-4B v6.0.1](release/MoSV-Qwen3-4B-v6.0.1/README.md) ·
  [Gemma 4 12B v6.0.1](release/MoSV-Gemma-4-12B-v6.0.1/README.md).

### Experts in each earlier model

Each model also has a "none" slot (all zeros): tokens the router sends to "none" pass through unchanged. The router
is not perfect, so other prompts can change too.

| Model | Expert layers | Expert | What it teaches |
|---|---|---|---|
| **MoSV-Qwen3-4B-Coder** | 9, 18, 27 | **debugging** | same habits as the v6.0.1 debugging expert below |
| | | **performance** | what limits the system first, concrete parts, what must stay correct, what to measure and what it costs |
| | | **security** | who could misuse it, what enforces each check, least access, rollback, what stays exposed |
| **MoSV-Qwen3-4B v6.0.1** | 9, 18, 27 | **debugging** | start from what the bug report shows, likely cause first tied to a clue, how to confirm it, no invented names, fix only if the cause is confirmed |
| | | **system design** | state the need and the facts, compare 2-3 options, tie trade-offs to the facts, pick the simplest that fits, name the risk |
| **MoSV-Gemma-4-12B v6.0.1** | 12, 24, 36 | **teaching** | speak to the child directly at the right level, small steps, a worked example, check understanding |
| | | **debugging** | same habits as above |
| | | **story** | open on something specific, concrete details, show feelings through action, no moral at the end |

Not every taught habit was learned; each card lists the weak ones under "Limits".

Older still: v3 and v4 (Qwen3-4B, 8 topics) are on Hugging Face at [mhndayesh/mosv](https://huggingface.co/mhndayesh/mosv);
v5 (Bonsai-4B, one engineering expert) is described in [docs/history/V5_BONSAI.md](docs/history/V5_BONSAI.md).

## The code

| Path | Job |
|---|---|
| `mosv/gate.py` | before training: the base model answers plain and told the rules, and each topic passes or fails |
| `mosv/make_answers.py` | the base model writes the training answers, told each topic's rules |
| `mosv/train.py` | fits the router, then trains all experts in one run (`--weight-decay`, norm bounds); `--tune-router` refits the later routers afterwards |
| `mosv/build.py` | writes the GGUF, the base model plus the router and the experts |
| `mosv/compare.py` | base model and your model side by side, with optional yes/no checks |
| `mosv/summary.py` | one result file per trained model, from the run's log and the compare reports: numbers only |
| `mosv/router.py` | fits, checks and tunes the router (prompt/answer region weights, disk shards or `--router-in-ram`, `--router-per-class`, sequential in-RAM fit) |
| `mosv/packed.py` | trains Gemma 4 on its own 4-bit GGUF, weights kept packed |
| `mosv/two_cards.py` | `--cards 2`: a model too big for one card, whole layers on each of two cards |
| `mosv/experts_qwen3.py`, `experts_gemma4.py` | the experts in PyTorch, laid out as llama.cpp runs them (`Steer.clamp_norms_` bounds Qwen3 norms) |
| `mosv/gguf_qwen3.py`, `gguf_gemma4.py` | the GGUF writers (`hy_v3` and `gemma4`) |
| `mosv/topics.py`, `behaviors.py`, `branches.py`, `checks.py` | your topics (`topics.toml`); the rules and checks of the released models; the Claude Haiku judge |
| `mosv/config.py`, `model.py`, `files.py` | this machine's settings (`mosv.toml`); the supported models; where files go |
| `mosv/answers.py`, `llama.py`, `core.py` | writing answers with `llama-server`; helpers the trainer and the router share |
| `router_data/` | the large router pipeline: fetch, collect, label, build, plus score, prompts and WildChat ([guide](docs/ROUTER_PIPELINE.md)) |
| `tests/` | `python -m pytest`: no GPU, no API call |
| `examples/`, `mosv.example.toml` | a small example to run first; the settings file to copy |
| `docs/`, `paper/`, `release/`, `results/` | guides and history; the paper; model cards; measured numbers |

Older code (RL trainers, the earlier gate, distillation, research scripts) is in git: tag `pre-cleanup-2026-12-01` and
commit `8de5985`. The training prompts of the released models are research data and are not in the repo.

## Where the idea comes from

This project adapts **"RL Post-Training in Diffusion Transformers Is Activation Steering"** by Tuna Han Salih Meral,
Kaan Oktay, Alec Helbling, Atakan Kara, Duen Horng Chau and Pinar Yanardag
([arXiv:2611.26627](https://arxiv.org/abs/2611.26627), project page <https://rl-is-steering.github.io>).
The paper shows that fixed steering vectors added to a frozen diffusion transformer recover most of what RL
fine-tuning gains. MoSV moves the idea to text LLMs, with one expert per topic and a per-token router, and trains
the experts supervised on finished answers.

## License

**Code, MoSV experts and routers: MIT.** Released GGUF files also contain the base model's weights, which stay under
their own licenses (Qwen3 and Gemma 4: Apache-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
