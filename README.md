# MoSV: Mixture of Steering Vectors

**A method, and the code for it, to teach a language model new habits without changing the model.** Small experts, one per
topic, are added next to three of its layers; a router decides for every token which expert acts, or none. You write down
the habits, the model's own answers become the training data, and the result is one GGUF file: the model format of
llama.cpp, an open-source program that runs models on your own machine.

**[Make your own model](docs/QUICKSTART.md)** · [How it works](#how-it-works) · [Results so far](#results-so-far) ·
[Paper (draft)](paper/mosv.md) · [Hugging Face collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb)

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
tested with the older v4 file only.

## What is in this repo

| You want to | Use |
|---|---|
| understand the idea | [How it works](#how-it-works), then [the paper draft](paper/mosv.md) |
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
python -m mosv.gate         --prompts examples/prompts_train.jsonl --out data/gate
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl --tune-router
python -m mosv.build        --run my_first --checkpoint steer_tuned.pt --out data/my_model.gguf
python -m mosv.compare      --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

- `mosv.gate`: prints `PASS` or `FAIL` per topic. It only reports; you decide what to train.
- `--check`: Claude Haiku answers each topic's yes/no questions about every answer. Without it nothing is judged.
- `--none FILE`: everyday prompts of any kind. The router learns to send them to no expert.
- `--tune-router`: optional. Without it, build with `python -m mosv.build --run my_first --out data/my_model.gguf`.
- The gate and the tune were not run on the example files: the recorded example run is older than both
  ([docs/QUICKSTART.md](docs/QUICKSTART.md#example-run)).

## How it works

The same structure works for any set of topics. This is the **general** picture, with topics A, B and C:

```mermaid
flowchart LR
  T["token inside<br/>an expert layer"] --> M["the layer's own MLP<br/>(frozen)"]
  T --> R{"router:<br/>picks one"}
  R -->|topic A| A["expert A"]
  R -->|topic B| B["expert B"]
  R -->|topic C| C["expert C"]
  R -->|anything else| N["none: adds zero"]
  M --> S(("add"))
  A --> S
  B --> S
  C --> S
  N --> S
  S --> O["next layer"]
```

| Part | What it is | What it does |
|---|---|---|
| **Base model** | a model the code supports: today Qwen3-4B and Gemma 4 12B | stays frozen: none of its weights are trained |
| **Expert**, one per topic | a small gated network at each of three layers (Qwen: 9, 18, 27; Gemma: 12, 24, 36). In Qwen: 3 matrices of 128 x 2,560 per layer, 2.9 million numbers per topic, about 6 MB | computes a **steering vector** from the current token and adds it to the output of that layer's MLP (Gemma rescales both before adding). It teaches *how to answer*, not new facts |
| **Router** | one linear layer at each of the three layers | at each layer, picks exactly one expert for each token. "none" adds zero, so tokens sent there pass through as in the plain model |

**Every token is routed again at each of the three layers,** so the expert can change between layers of one pass. The
second and third layer read states that the experts before them have already changed. That is why training ends with a
router tune (step 6 [below](#how-a-model-is-trained)): those two routers are fitted again while the trained experts act.

**Where the name comes from.** The first versions (v1-v3) added one fixed vector per topic. The experts replace that fixed
vector with one computed for each token; "mixture" is the router choosing among them.

### Example: MoSV-Qwen3-4B-Coder

Here topic A is **debugging**, B is **performance** and C is **security**. Someone writes:

> *"After updating to 2.3, the app closes when I open a large file. Log: OutOfMemoryError."*

1. **Router:** most tokens of this text look like a bug report, so it picks the `debugging` expert. For "write me a birthday
   message" it picks `none`.
2. **Expert:** for every token sent to it, it adds a vector that pushes the answer toward the debugging habits.
3. **Answer:** instead of one confident guess, the model is pushed to name the clue (large file, `OutOfMemoryError`, since 2.3),
   tie each possible cause to it, and say how to confirm it, such as "open the same file in 2.2 and compare memory".

*This shows the idea; it is not a real output. The habits are learned partly, not always: on 40 unseen bug reports the base
model passed 0.09 of the debugging checks and this model 0.59 ([Results so far](#results-so-far)).*

## How a model is trained

| Step | What happens | Command |
|---|---|---|
| 1. Write the habits | each topic gets a short list of rules, such as "say how to confirm each cause", and yes/no checks for them | `topics.toml` |
| 2. Check the rules (the gate) | on some training questions the base model answers twice, plain and told the rules, and Claude Haiku judges both. A topic passes when the habits rise by at least 0.10 and the guard falls by at most 0.05 | `mosv.gate` |
| 3. Make the answers | the **same base model** answers real questions while it is told the rules. Answers that did not finish are dropped; with `--check`, also answers that do not show the habits | `mosv.make_answers` |
| 4. Train the router | a linear layer per expert layer learns from labeled texts, the run's own training answers among them, which topic their tokens belong to | `mosv.train`, its step 1 |
| 5. Train the experts | **supervised**: the model sees the question **without** the rules and learns to give the answer it gave **with** them. All experts in one run | `mosv.train`, its step 2 |
| 6. Tune the router | the routers of the second and third expert layer are fitted again, one at a time, while the trained experts act. A layer keeps its earlier router when that one routes held-out texts as well or better | `mosv.train --tune-router`, its step 3 |
| 7. Build | the base GGUF plus the router and the experts become one GGUF | `mosv.build` |
| 8. Compare | unseen questions, plain prompts, base model and your model side by side | `mosv.compare` |

In short: the model is told how to behave, its usable answers are kept, and the experts learn to behave that way without
being told.

- **Why the gate:** the experts learn the told answers, so what the rules cost there, the trained model costs too
  ([docs/LOCKED_FIXES.md](docs/LOCKED_FIXES.md) F-10). The gate only reports. The released models were trained before
  it existed.
- **What the tune gained so far:** little. Measured once, on Qwen3-4B: the two tuned layers routed under 1 point more
  of the held-out tokens right (mean over the classes), and the test counts hardly moved
  ([numbers](docs/ROUTER_PIPELINE.md#the-router-tune-step-8)). It is cheap insurance, not a measured gain. Gemma 4 12B:
  not measured yet.
- `python -m mosv.summary` writes one result file per trained model: numbers only, no prompts and no answers.

**No reinforcement learning (RL) in the current method.** v1-v3, v5 and v6.0 used RL; v4 was distilled from v3's vectors.
v6.0, RL on Gemma 4 12B, gave no gain, and v6.0.1 replaced it with the supervised training above
([history](docs/history/README.md)).

## Results so far

Three models are released. **All three were trained with earlier versions of the method**, so read them as what those
versions did. New results for both base models (Gemma 4 12B and Qwen3-4B) with the current method are in progress.

<p align="center">
  <a href="https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb"><img src="docs/img/collection_card.svg" width="720" alt="MoSV collection on Hugging Face"></a>
</p>

| Model | Released | Base file | Made with | Test |
|---|---|---|---|---|
| [MoSV-Qwen3-4B-Coder](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Coder) | 2026-12-02 | Qwen3-4B-Instruct-2507, Q8_0 | the first run of the router pipeline: first version of the performance rules; performance and security answers not checked before training | 40 unseen prompts per topic; **not** a locked test |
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

- **Behavior:** the share of the topic's four yes/no checks that an answer passes, averaged over the prompts. Plain
  prompts, no rules told. One judge (Claude Haiku), one judging round.
- **Better / worse / same:** the number of prompts where the MoSV answer passes more, fewer or the same number of checks
  as the base answer to the same prompt.
- **The checks test the taught habits, not whether the facts are right.**
- **Topics that were not trained moved too.** Example: Gemma 4 12B v6.0.1 on its 42 engineering prompts, 0.77 → 0.71,
  7 better / 16 worse / 19 same. The cards list every topic.
- Sources: [results/](results/README.md) (`coder_qwen3_4b.json`, `qwen4b_eval_test_qwen_sd_dbg_steer_0069.json`,
  `v6_0_1_eval_test_gemma_v601_steer_0100.json`) and the model cards, which also give the limits and how to run each
  model: [Coder](release/MoSV-Qwen3-4B-Coder/README.md) · [Qwen3-4B v6.0.1](release/MoSV-Qwen3-4B-v6.0.1/README.md) ·
  [Gemma 4 12B v6.0.1](release/MoSV-Gemma-4-12B-v6.0.1/README.md).

### Experts in each released model

Each model also has a "none" slot (all zeros): prompts outside its topics are answered by the plain base model.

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

Earlier models: v3 and v4 (Qwen3-4B, 8 topics) are on Hugging Face at [mhndayesh/mosv](https://huggingface.co/mhndayesh/mosv);
v5 (Bonsai-4B, one engineering expert) is described in [docs/history/V5_BONSAI.md](docs/history/V5_BONSAI.md).

## The code

| Path | Job |
|---|---|
| `mosv/gate.py` | before training: the base model answers plain and told the rules, and each topic passes or fails |
| `mosv/make_answers.py` | the base model writes the training answers, told each topic's rules |
| `mosv/train.py` | fits the router, then trains all experts in one run; `--tune-router` refits the later routers afterwards |
| `mosv/build.py` | writes the GGUF, the base model plus the router and the experts |
| `mosv/compare.py` | base model and your model side by side, with optional yes/no checks |
| `mosv/summary.py` | one result file per trained model, from the run's log and the compare reports: numbers only |
| `mosv/router.py` | fits, checks and tunes the router; keeps the hidden states on disk so memory stays flat |
| `mosv/packed.py` | trains Gemma 4 on its own 4-bit GGUF, weights kept packed |
| `mosv/two_cards.py` | `--cards 2`: a model too big for one card, whole layers on each of two cards |
| `mosv/experts_qwen3.py`, `experts_gemma4.py` | the experts in PyTorch, laid out as llama.cpp runs them |
| `mosv/gguf_qwen3.py`, `gguf_gemma4.py` | the GGUF writers (`hy_v3` and `gemma4`) |
| `mosv/topics.py`, `behaviors.py`, `branches.py`, `checks.py` | your topics (`topics.toml`); the rules and checks of the released models; the Claude Haiku judge |
| `mosv/config.py`, `model.py`, `files.py` | this machine's settings (`mosv.toml`); the supported models; where files go |
| `mosv/answers.py`, `llama.py`, `core.py` | writing answers with `llama-server`; helpers the trainer and the router share |
| `router_data/` | the large router pipeline: fetch, collect, label, build, plus score, prompts and WildChat ([guide](docs/ROUTER_PIPELINE.md)) |
| `tests/` | `python -m pytest`: no GPU, no API call |
| `examples/`, `mosv.example.toml` | a small example to run first; the settings file to copy |
| `docs/`, `paper/`, `release/`, `results/` | guides and history; the paper draft; model cards; measured numbers |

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
