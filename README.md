# MoSV: Mixture of Steering Vectors

**Models:** [Hugging Face collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb) · **Code:** [GitHub](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors)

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

MoSV teaches a language model **new habits** for chosen topics without changing the model. Small **experts** are added
next to three of its layers, one expert per topic, and a **router** decides for every token which expert acts, or none.
The result is one GGUF file that stock llama.cpp and LM Studio run.

> [!WARNING]
> **Experimental.** MoSV is a research project, not a product. The models are tested only on the prompts described
> here, judged by one model (Claude Haiku), in English. Do not use them in production or for anything that matters.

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

*This shows the idea; it is not a real output. Measured results are under [Models](#models). The habits are learned partly,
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

## Models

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

### MoSV-Qwen3-4B-Coder

`MoSV-Qwen3-4B-Coder-Q8_0.gguf` (4.30 GB): Qwen3-4B Q8_0 with 4 experts (none, debugging, performance, security) at layers
9, 18 and 27. For engineering questions; it is not trained to write code better.

| Topic (40 unseen questions each) | Behavior, base → MoSV | Better / worse / same | Soundness, base → MoSV | Answer tokens |
|---|---|---|---|---|
| **Debugging** | 0.09 → **0.59** | 39 / 0 / 1 | 0.97 → 1.00 | 1,533 → 912 |
| **Performance** | 0.21 → **0.47** | 26 / 2 / 12 | 0.50 → 0.62 | 1,544 → 1,488 |
| **Security** | 0.34 → **0.78** | 29 / 2 / 9 | 0.70 → 0.75 | 1,538 → 1,431 |

No locked test was run, and untrained topics were not compared. Results and limits in full:
[release/MoSV-Qwen3-4B-Coder/README.md](release/MoSV-Qwen3-4B-Coder/README.md).

### MoSV-Qwen3-4B v6.0.1

`MoSV-Qwen3-4B-v6.0.1-Q8_0.gguf` (4.30 GB): Qwen3-4B Q8_0 with 3 experts (none, debugging, system design) at layers
9, 18 and 27, top-1 per token, as llama.cpp's `hy_v3` architecture.

```
llama-server -m MoSV-Qwen3-4B-v6.0.1-Q8_0.gguf -ngl 99 -fa on --jinja
```

Qwen's sampling: temperature 0.7, top_k 20, top_p 0.8, min_p 0. Test set (no rules in the prompt, answered by the GGUF
in llama.cpp, each answer judged alone by Claude Haiku with yes/no checks):

| Topic | Prompts | Behavior, base → MoSV | Correctness, base → MoSV | Answer tokens | MoSV better on |
|---|---|---|---|---|---|
| **Debugging** | 43 | 0.11 → **0.63** | 1.00 → 1.00 | 1,438 → 839 | **97.7%** |
| **System design** | 60 | 0.41 → **0.68** | 0.70 → 0.78 | 1,772 → 1,042 | **79.2%** |
| Explanation (not trained) | 43 | 0.26 → 0.23 | 0.58 → 0.77 | 734 → 713 | 41.9% |
| Teaching (not trained) | 43 | 0.80 → 0.81 | 0.47 → 0.40 | 942 → 923 | 50.0% |
| Story (not trained) | 43 | 0.35 → 0.40 | 0.93 → 0.93 | 1,045 → 1,002 | 54.7% |
| Email (not trained) | 43 | 0.50 → 0.44 | 0.98 → 0.98 | 456 → 441 | 41.9% |

Every test answer of the two trained topics, base and MoSV side by side with each check's verdict:
[results/qwen4b_test_answers.pdf](results/qwen4b_test_answers.pdf). Model card:
[release/MoSV-Qwen3-4B-v6.0.1/README.md](release/MoSV-Qwen3-4B-v6.0.1/README.md).

### MoSV-Gemma-4-12B v6.0.1

`MoSV-Gemma-4-12B-v6.0.1-Q4_K_M.gguf` (7.16 GB): Gemma 4 12B with 4 experts (none, debugging, story, teaching) at
layers 12, 24 and 36. Gemma's sampling: temperature 1.0, top_k 64, top_p 0.95, thinking off. Answers are 25% shorter
at the same token speed (llama-bench 60.0 vs 58.1 tok/s on one card). Model card:
[release/MoSV-Gemma-4-12B-v6.0.1/README.md](release/MoSV-Gemma-4-12B-v6.0.1/README.md), write-up
[paper/paper_v6_0_1.md](paper/paper_v6_0_1.md), speed test [results/speed_v6_0_1/](results/speed_v6_0_1/README.md).

## Train your own (Windows, PowerShell, ROCm venv)

```powershell
$env:MOSV_MODEL = "qwen4b"                                # omit for Gemma 4 12B
python -m v6_0_1.train --run <name> --data data.jsonl     # any data: {"topic", "prompt", "answer"} per line
python -m v6_0_1.evaluate --run <name> --checkpoint steer_XXXX.pt --split dev
```

Step 1 of the run fits the router on the data, step 2 trains the experts. Each topic needs 20 answers or more. The experts
learn what the answers contain, so filter the data first; answers from other sources are not tested yet.

- **More router data, in groups:** [docs/ROUTER_PIPELINE.md](docs/ROUTER_PIPELINE.md), from download to trained experts.
- **Reuse a router:** `--reuse-router [FILE]` skips step 1. With the saved router and data, an earlier run reproduced all
  5,898,240 expert numbers of MoSV-Qwen3-4B v6.0.1.
- **Big model:** `--cards 2` splits the layers over two cards (native Windows only).
- Testing a checkpoint needs a Claude API key file; its path is in `v6_0_1/checks.py`.

### How v6.0.1 was made

Both v6.0.1 models also used a gate and a filter: a topic was trained only if telling the rules helped by at least 15
points without hurting correctness, and an answer was kept only if it finished, passed every guard, passed 3 of 4
checks and beat the plain answer. That code was archived on 2026-12-01 (last in git at `8de5985`).

## Repository map

| Path | Job |
|---|---|
| `v6_0_1/` | **The method:** `model.py` (base model per `MOSV_MODEL`), `train.py` (the trainer), `core.py` (its shared pieces), `router.py`, `behaviors.py` and `checks.py` (test questions), `evaluate.py` |
| `v6_0_1/two_cards.py` | Layer split over two cards for big models (`--cards 2`) |
| `v6/`, `v5/` | Expert layers (`steer.py`); `v6/verify.py` checks them inside llama.cpp |
| `router_data/` | Router data pipeline: fetch, collect, label, build, answers ([docs/ROUTER_PIPELINE.md](docs/ROUTER_PIPELINE.md)) |
| `moe/` | GGUF writing (`export.py`, `live_gguf.py`, `gemma_host.py`) |
| `reports/compare_pdf.py` | Side-by-side PDF of base and MoSV answers from an evaluation |
| `reports/sort_design_data.py`, `rank_design_data.py` | Haiku filters that picked the system-design prompts |
| `reports/speed_v6_0_1.py` | Controlled speed test, base vs MoSV |
| `release/` | Hugging Face model cards |
| `docs/bible/` | One design bible per base model |
| `test_v6_0_1.py`, `test_two_cards.py`, `test_branches.py`, `test_router_data.py`, `test_model_switch.py`, `test_v5.py` | Tests (`python -m pytest`) |

Code of the earlier versions (v3 control vectors, v4 MoE distillation, the RL trainers) is at the git tag
**`pre-cleanup-2026-12-01`**; the gate, answer-writing and one-model code is last at `8de5985`. The write-ups stay in `paper/`
and `docs/`.

## Where the idea comes from

This project adapts **"RL Post-Training in Diffusion Transformers Is Activation Steering"** by Tuna Han Salih Meral,
Kaan Oktay, Alec Helbling, Atakan Kara, Duen Horng Chau and Pinar Yanardag
([arXiv:2611.26627](https://arxiv.org/abs/2611.26627), project page <https://rl-is-steering.github.io>).
The paper shows that fixed steering vectors added to a frozen diffusion transformer recover most of what RL
fine-tuning gains. MoSV moves the idea to text LLMs, with one expert per topic and a per-token router, and trains
the experts supervised on finished answers.

## Hardware rules (measured on this box)

- **One model copy per card. Never tensor parallel.**
- Prefer the second card (no display).

## License

**Code, MoSV experts and routers: MIT.** Released GGUF files also contain the base model's weights, which stay under
their own licenses (Qwen3 and Gemma 4: Apache-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
