# MoSV: Mixture of Steering Vectors

**A method, and the code for it, to teach a language model new habits without changing the model.** Small experts, one per
topic, are added next to three of its layers; a router decides for every token which expert acts, or none. You write down
the habits, the model's own answers become the training data, and the result is one GGUF that stock llama.cpp and LM
Studio run.

**[Make your own model](docs/QUICKSTART.md)** · [How it works](#how-it-works) · [Models made with it](#models-made-with-it) ·
[Paper](paper/paper_v6_0_1.md) · [Hugging Face collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb)

> [!WARNING]
> **Experimental.** MoSV is a research project, not a product. The models are tested only on the prompts described
> here, judged by one model (Claude Haiku), in English. Do not use them in production or for anything that matters.

> [!NOTE]
> **Built and tested on AMD** (two RX 9070 XT, ROCm PyTorch on native Windows, llama.cpp with Vulkan). On **NVIDIA** it should
> need little: a CUDA build of PyTorch and llama.cpp, and `cards = ["CUDA0"]` in `mosv.toml`. It is not tested there, so you may
> have to change some code. If you get it running on NVIDIA or Linux, a pull request is welcome.

## What is in this repo

| You want to | Use |
|---|---|
| understand the idea | [How it works](#how-it-works), then [the paper](paper/paper_v6_0_1.md) |
| make a model with your own topics | [docs/QUICKSTART.md](docs/QUICKSTART.md): 9 steps, with a small example to run first |
| train a router on a lot of data | [docs/ROUTER_PIPELINE.md](docs/ROUTER_PIPELINE.md) |
| see what worked, what failed and why | [docs/README.md](docs/README.md): the research history |

```
topics.toml + prompts -> make_answers -> train (router, then experts) -> build -> compare -> your GGUF
```

```
export MOSV_MODEL=qwen4b
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
python -m mosv.train        --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
python -m mosv.build        --run my_first --out data/my_model.gguf
python -m mosv.compare      --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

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
| **Base model** | any model the code supports (today Qwen3-4B and Gemma 4 12B) | stays frozen: none of its weights are trained |
| **Expert**, one per topic | a small gated network at each of three layers (Qwen: 9, 18, 27; Gemma: 12, 24, 36). In Qwen: 3 matrices of 128 x 2,560 per layer, 2.9 million numbers per topic, about 6 MB | computes a **steering vector** from the current token and adds it to the output of that layer's MLP (Gemma rescales both before adding). It teaches *how to answer*, not new facts |
| **Router** | one linear layer at each of the three layers | at each layer, picks exactly one expert for each token. "none" adds zero, so tokens sent there pass through as in the plain model |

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

*This shows the idea; it is not a real output. Measured results are under [Models made with it](#models-made-with-it). The habits are learned partly,
not always: the base model showed them in 9 % of the debugging checks, this model in 59 %.*

## How the models are trained

| Step | In general | Example: MoSV-Qwen3-4B-Coder |
|---|---|---|
| 1. Write the habits | each topic gets a short list of rules, such as "say how to confirm each cause" | 3 topics |
| 2. Train the router | a linear layer learns from labeled texts which topic their tokens belong to | 36,458 texts in 4 classes (3 topics + none), 19 min |
| 3. Make the answers | the **same base model** answers real questions while it is told the rules; unusable answers are dropped | 350 answers: 174 debugging (from v6.0.1, each one checked), 81 performance and 95 security (kept if they finished; quality not checked) |
| 4. Train the experts | **supervised**: the model sees the question **without** the rules and learns to give the answer it gave **with** them. All experts in one run | 316 answers train, 34 measure the loss; 60 steps, 11 min, 10.2 GB on one 16 GB card; step 50 was released |
| 5. Test | plain questions not used in training, base and MoSV side by side, yes/no checks by Claude Haiku | 120 questions, 40 per topic |

The order of 2 and 3 can change: the v6.0.1 models made their answers first, and one command can also train the router on
the answers and then the experts.

In short: the model is told how to behave, its usable answers are kept, and the experts learn to behave that way without
being told. There is **no reinforcement learning** in the current models: it was used in v3-v6.0, gave no gain on strong
models, and its reward was mostly judge noise.

## Models made with it

These show what the method does. The code makes them, and can make yours.

<p align="center">
  <a href="https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb"><img src="docs/img/collection_card.svg" width="720" alt="MoSV collection on Hugging Face"></a>
</p>

<table>
  <tr>
    <td><a href="https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Coder"><img src="https://cdn-thumbnails.huggingface.co/social-thumbnails/models/mhndayesh/MoSV-Qwen3-4B-Coder.png" width="400" alt="mhndayesh/MoSV-Qwen3-4B-Coder on Hugging Face"></a></td>
    <td><a href="https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B-v6.0.1"><img src="https://cdn-thumbnails.huggingface.co/social-thumbnails/models/mhndayesh/MoSV-Gemma-4-12B-v6.0.1.png" width="400" alt="mhndayesh/MoSV-Gemma-4-12B-v6.0.1 on Hugging Face"></a></td>
  </tr>
  <tr>
    <td><a href="https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-v6.0.1"><img src="https://cdn-thumbnails.huggingface.co/social-thumbnails/models/mhndayesh/MoSV-Qwen3-4B-v6.0.1.png" width="400" alt="mhndayesh/MoSV-Qwen3-4B-v6.0.1 on Hugging Face"></a></td>
    <td><a href="https://huggingface.co/mhndayesh/mosv"><img src="https://cdn-thumbnails.huggingface.co/social-thumbnails/models/mhndayesh/mosv.png" width="400" alt="mhndayesh/mosv on Hugging Face"></a></td>
  </tr>
</table>


| Model | Base | Experts (trained topics) | Locked test, behavior base → MoSV (MoSV better on) | Download |
|---|---|---|---|---|
| **MoSV-Qwen3-4B-Coder** (2026-12-02) | Qwen3-4B-Instruct-2507, Q8_0 | debugging, performance, security | no locked test; 40 unseen prompts each: debugging 0.09 → **0.59** (39 better, 0 worse), performance 0.21 → **0.47** (26 / 2), security 0.34 → **0.78** (29 / 2) | [MoSV-Qwen3-4B-Coder](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Coder) |
| **MoSV-Qwen3-4B v6.0.1** (2026-11-30) | Qwen3-4B-Instruct-2507, Q8_0 | debugging, system design | debugging 0.11 → **0.63** (98%), system design 0.41 → **0.68** (79%) | [MoSV-Qwen3-4B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-v6.0.1) |
| **MoSV-Gemma-4-12B v6.0.1** (2026-11-27) | Gemma 4 12B, Q4_K_M | teaching, debugging, story | teaching 0.58 → **0.97** (98%), debugging 0.17 → **0.44** (81%), story 0.73 → **0.81** (62%) | [MoSV-Gemma-4-12B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B-v6.0.1) |
| Earlier: v3, v4 (Qwen3-4B), v5 (Bonsai-4B) | | 8 topics (v3/v4), engineering (v5) | see the model card | [mhndayesh/mosv](https://huggingface.co/mhndayesh/mosv) |

### Experts in each model

Each model also has a "none" slot (all zeros): prompts outside its topics are answered by the plain base model.

| Model | Expert layers | Experts | What each expert teaches |
|---|---|---|---|
| **MoSV-Qwen3-4B-Coder** | 9, 18, 27 | **debugging** | same habits as below |
| | | **performance** | what limits the system first, concrete parts, what must stay correct, what to measure and what it costs |
| | | **security** | who could misuse it, what enforces each check, least access, rollback, what stays exposed |
| **MoSV-Qwen3-4B v6.0.1** | 9, 18, 27 | **debugging** | start from what the bug report shows, likely cause first tied to a clue, how to confirm it, no invented names, fix only if the cause is confirmed |
| | | **system design** | state the need and the facts, compare 2-3 options, tie trade-offs to the facts, pick the simplest that fits, name the risk |
| **MoSV-Gemma-4-12B v6.0.1** | 12, 24, 36 | **teaching** | speak to the child directly at the right level, small steps, a worked example, check understanding |
| | | **debugging** | same habits as above |
| | | **story** | open on something specific, concrete details, show feelings through action, no moral at the end |
| v5 (Bonsai-4B 1-bit) | 9, 18, 27 | **engineering** | engineering answers scored on the v5 rubric; answers 268 vs 1,212 tokens, no loops |
| v4 / v3 (Qwen3-4B) | 9, 18, 27 | **8:** debugging, professional email, story, teaching, explanation, how-to guide, engineering, math solving | one rubric per topic (v3: one vector per topic, picked per prompt; v4: per token) |

Each v6.0.1 model has a **design bible** that locks every choice:
Qwen3-4B [docs/bible/qwen4b.md](docs/bible/qwen4b.md), Gemma 4 12B [docs/V6_GEMMA.md](docs/V6_GEMMA.md) sections 6-8.

Results in full, limits and how to run each one: [Coder](release/MoSV-Qwen3-4B-Coder/README.md) ·
[Qwen3-4B v6.0.1](release/MoSV-Qwen3-4B-v6.0.1/README.md) · [Gemma 4 12B v6.0.1](release/MoSV-Gemma-4-12B-v6.0.1/README.md).
The Coder's numbers come from 40 unseen questions per topic; its locked test was not run.

## The code

| Path | Job |
|---|---|
| `mosv/` | **the method**: one package, the files below |
| `mosv/topics.py`, `behaviors.py`, `branches.py` | what is taught: your topics (`topics.toml`); the topics of the released models |
| `mosv/make_answers.py`, `answers.py`, `llama.py` | the model writes the training answers with llama.cpp |
| `mosv/train.py`, `router.py`, `core.py` | the trainer: router first, then all experts in one run |
| `mosv/packed.py`, `two_cards.py` | big models: Gemma 4 trained on its own 4-bit GGUF; layers split over two cards |
| `mosv/experts_qwen3.py`, `experts_gemma4.py` | the experts, laid out as llama.cpp runs them |
| `mosv/build.py`, `gguf_qwen3.py`, `gguf_qwen3_live.py`, `gguf_gemma4.py` | the GGUF: base model plus router and experts |
| `mosv/compare.py`, `checks.py` | base and MoSV side by side, yes/no checks |
| `mosv/model.py`, `config.py`, `files.py` | the supported models and this machine's settings (`mosv.toml`) |
| `mosv/evaluate.py`, `verify.py` | how the released models were tested (needs their private test data) |
| `router_data/` | the large router pipeline: fetch, collect, label, score, build, WildChat |
| `tests/` | `python -m pytest` |
| `examples/`, `mosv.example.toml` | a small example to run first; the settings to copy |
| `docs/`, `paper/`, `release/`, `results/` | guides and history; papers; model cards; measured numbers |

Older code (RL trainers, the gate, distillation, research scripts) is in git: tag `pre-cleanup-2026-12-01` and commit
`8de5985`. The training prompts of the released models are research data and are not in the repo.

## Where the idea comes from

This project adapts **"RL Post-Training in Diffusion Transformers Is Activation Steering"** by Tuna Han Salih Meral,
Kaan Oktay, Alec Helbling, Atakan Kara, Duen Horng Chau and Pinar Yanardag
([arXiv:2611.26627](https://arxiv.org/abs/2611.26627), project page <https://rl-is-steering.github.io>).
The paper shows that fixed steering vectors added to a frozen diffusion transformer recover most of what RL
fine-tuning gains. MoSV moves the idea to text LLMs, with one expert per topic and a per-token router, and trains
the experts supervised on finished answers.

## Hardware notes (two 16 GB AMD cards, native Windows)

- **One model copy per card. Never tensor parallel.**
- Prefer the second card (no display).

## License

**Code, MoSV experts and routers: MIT.** Released GGUF files also contain the base model's weights, which stay under
their own licenses (Qwen3 and Gemma 4: Apache-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
