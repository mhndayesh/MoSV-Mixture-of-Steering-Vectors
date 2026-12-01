# MoSV: Mixture of Steering Vectors

**Models:** [Hugging Face collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb) · **Code:** [GitHub](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors)

<p align="center">
  <a href="https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb"><img src="https://cdn-thumbnails.huggingface.co/social-thumbnails/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb.png" width="640" alt="MoSV collection on Hugging Face"></a>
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

A frozen language model gets small **steering experts**, one per topic, and a router that picks one per token, or
"none". The model's own weights never change: the experts are a few MB against several GB for the model, and the
result ships as one GGUF that stock llama.cpp and LM Studio run.

> [!WARNING]
> **Experimental.** MoSV is a research project, not a product. The models are tested only on the prompts described
> here, judged by one model (Claude Haiku), in English. Do not use them in production or for anything that matters.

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
9, 18 and 27. Made with the router pipeline ([docs/ROUTER_PIPELINE.md](docs/ROUTER_PIPELINE.md)) and direct training on 350
answers (11 min). Same command and sampling as below. Model card with results and limits:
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

## Training: the default method

Train the experts directly on a file of finished answers, like fine-tuning a LoRA. One copy of the model, one card, no
answer writing and no judge while training:

```powershell
$env:MOSV_MODEL = "qwen4b"                                # omit for Gemma 4 12B
python -m v6_0_1.train --run <name>                       # the model's saved data
python -m v6_0_1.train --run <name> --data data.jsonl     # any data: {"topic", "prompt", "answer"} per line
```

Step 1 fits the router on the data, step 2 trains the experts. On the released Qwen3-4B data (387 answers) with
`--reuse-router` this takes 13 minutes and reproduces the released experts exactly. Add
`--cards 2` (native Windows) only for a model that does not fit one card. The experts learn what the answers contain,
so filter the data first; downloaded answers have not been tested yet.

## How the released models were made (v6.0.1)

Steps 1 and 2 are history: their code is archived on the owner's PC 2026-12-01; last in git at `8de5985`.

1. **Headroom gate:** write plain and "told" answers (the model given the topic's rules) on 60 dev prompts. Train a
   topic only if told beats plain by at least 15 points, the correctness guard drops at most 10, and the yes/no
   checker agrees with itself at least 85% of the time.
2. **Tell, check, keep:** per train prompt, 1 plain and 2 told answers. Keep a told answer only if it finished,
   passed every guard, passed at least 3 of 4 behavior checks and beat the plain answer.
3. **Train:** supervised cross-entropy on the kept answers, with the *plain* prompt as input, so the experts learn to
   behave as told without being told. Base model frozen; only the experts train.
4. **Router:** one linear router per expert layer, fitted on the base model's hidden states; one router per base
   model, reused by every run and refitted only when a new topic is added.
5. **Pick on dev, test once** on prompts set aside before any training.

Reinforcement learning (v3-v6.0) is not part of the method: on strong models it gave no gain over supervised
training, and judge noise swamped the reward.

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

Code of the earlier versions (v3 control vectors, v4 MoE distillation, the RL trainers) was removed from `main` on
2026-12-01. It is kept at the git tag **`pre-cleanup-2026-12-01`**; the write-ups stay in `paper/` and `docs/`. The
gate, the answer-writing pipeline, the one-model trainer and the last RL code followed the same day (last at `8de5985`).

## Train and test (Windows, PowerShell, ROCm venv; testing needs both cards free)

```powershell
$env:MOSV_MODEL = "qwen4b"            # omit for Gemma 4 12B
python -m v6_0_1.train --run <name>
python -m v6_0_1.evaluate --run <name> --checkpoint steer_XXXX.pt --split dev
python -m v6_0_1.evaluate --run <name> --checkpoint steer_XXXX.pt --split test     # once, for the picked checkpoint
python reports/compare_pdf.py --eval-dir data_review/qwen4b/eval --tag test_<name>_steer_XXXX --topics debugging system_design --out results/<name>.pdf
```

Settings, data and measured speeds per model: the model's design bible. The Haiku key is read from
`C:\projects\api\claude.txt`.

## Where the idea comes from

This project adapts **"RL Post-Training in Diffusion Transformers Is Activation Steering"** by Tuna Han Salih Meral,
Kaan Oktay, Alec Helbling, Atakan Kara, Duen Horng Chau and Pinar Yanardag
([arXiv:2611.26627](https://arxiv.org/abs/2611.26627), project page <https://rl-is-steering.github.io>).
The paper shows that fixed steering vectors added to a frozen diffusion transformer recover most of what RL
fine-tuning gains. MoSV moves the idea to text LLMs, with one expert per topic and a per-token router, and trains
the experts supervised on checked answers.

## Hardware rules (measured on this box)

- **One model copy per card. Never tensor parallel.**
- Prefer the second card (no display).

## License

**Code, MoSV experts and routers: MIT.** Released GGUF files also contain the base model's weights, which stay under
their own licenses (Qwen3 and Gemma 4: Apache-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
