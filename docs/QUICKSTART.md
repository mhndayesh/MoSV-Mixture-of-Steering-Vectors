# Make your own MoSV model

From nothing to one GGUF with your own experts. Follow it once with the small example in `examples/` (two topics: cooking
and study plans), then put in your own files. Commands are the same on Windows and Linux; only native Windows with AMD
cards is tested. On NVIDIA: install the CUDA builds of PyTorch and llama.cpp and use `cards = ["CUDA0"]`; you may have to change
some code, and pull requests are welcome.

You need: Python 3.12, one GPU with 12 GB or more for Qwen3-4B, about 20 GB of disk, and a llama.cpp `llama-server`.

## 1. Install

```
git clone https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors
cd MoSV-Mixture-of-Steering-Vectors
pip install torch            # the build for your GPU, see https://pytorch.org
pip install -r requirements.txt
python -m pytest             # no GPU needed
```

## 2. Get the model

```
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/qwen3-4b/hf
```

Also put a **Qwen3-4B-Instruct-2507 Q8_0 GGUF** at `models/qwen3-4b/Qwen3-4B-Instruct-2507-Q8_0.gguf`: download one, or make it
with llama.cpp's `convert_hf_to_gguf.py --outtype q8_0`. The folder trains, the GGUF writes answers and becomes your model.

## 3. Settings

Copy `mosv.example.toml` to `mosv.toml` and set: the path of `llama-server`, your card's llama.cpp name
(`llama-server --list-devices`) and the model files. Then pick the model:

```
export MOSV_MODEL=qwen4b          # PowerShell: $env:MOSV_MODEL = "qwen4b"
```

## 4. Say what to teach: `topics.toml`

Copy `examples/topics.toml` to `topics.toml`. Each topic has **rules** (the habits, told to the model when it writes the
training answers), **checks** (yes/no questions, yes = the habit is there) and **guards** (must not get worse).

- Teach **how** to answer, something the model can already do when told. Experts do not add facts or skill.
- Few topics that do not overlap. If you would often say "both", merge them ([why](ROUTER_PIPELINE.md#how-to-make-data-in-groups)).
- A rule must fit every prompt of its topic. A habit that shows in only two thirds of the answers is learned weakly.

## 5. Your prompts

Three files, one JSON object per line:

| File | Content | How many |
|---|---|---|
| `prompts_train.jsonl` | `{"topic", "prompt"}` real questions | at least 25 per topic to try it, 100-300 for a real model |
| `prompts_test.jsonl` | `{"topic", "prompt"}` never used for training | 40 or more per topic for a real result |
| `everyday.jsonl` | `{"prompt"}` anything else: what the experts must leave alone | 50 to try it, thousands for a real model |

## 6. Make the answers

```
python -m v6_0_1.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
```

The base model answers while it is told the rules. `--check` keeps only answers that show the habits (Claude Haiku, needs
`ANTHROPIC_API_KEY`; a fraction of a cent per answer). Without it every finished answer is kept: then read some yourself.
A topic needs 20 kept answers.

## 7. Train

```
python -m v6_0_1.train --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
```

Step 1 fits the router, step 2 the experts. Look at `checkpoints/qwen4b/my_first/log.jsonl` (also printed):

- `router` -> `held_out_accuracy`: share of unseen tokens sent to the right expert. Under about 0.8 for a topic: more data,
  or topics that overlap.
- `eval` -> `val_ce` must fall; `gap_closed` near 1 means it behaves almost as if it were told the rules.

## 8. Build and compare

```
python -m v6_0_1.build --run my_first --out data/my_model.gguf
python -m v6_0_1.compare --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

`data/report.md` holds every answer of both models; `data/report.json` the numbers. **Read the answers.** The checks measure
the habits you taught, not whether the facts are right.

## 9. Use it

```
llama-server -m data/my_model.gguf -ngl 99 -fa on --jinja
```

Or open it in LM Studio. The GGUF uses llama.cpp's `hy_v3` (Qwen3) or `gemma4` architecture.

## Gemma 4 12B

Same steps with `MOSV_MODEL=gemma12b`. It trains on **Google's own 4-bit file** (`google/gemma-4-12B-it-qat-q4_0-gguf`, 7.0 GB),
the same weights it ships with: they stay packed on the card and are unpacked layer by layer while computing, so the 12B
model needs about 11 GB to train. The full Gemma folder (`google/gemma-4-12B-it`) is only read for its config and tokenizer;
download it without the weights: `hf download google/gemma-4-12B-it --exclude "*.safetensors" --local-dir models/gemma4-12b/hf`.

Measured (one RX 9070 XT): PyTorch with the packed file picks the same next word as llama.cpp with that file 97.8 % of the
time (640 words); a training step of 16 answers takes 14-21 s at 10.7-11.3 GB (Qwen3-4B in bf16: about 11 s, 10.2 GB).

## Going further

- **A bigger router** from thousands of labeled prompts: [ROUTER_PIPELINE.md](ROUTER_PIPELINE.md), with a full worked example.
  Your own version only needs `train.jsonl` and `held.jsonl` (`{"label", "prompt"}`, optional `"answer"`) in a folder:
  `--router-data FOLDER`.
- **Answers you already have** (any source): skip step 6. The experts learn what they contain, so filter them.
- **Another model:** add a `[models.NAME]` section to `mosv.toml` (families `qwen3` and `gemma4`; `packed = true` trains a
  Gemma 4 GGUF in Q4_0, Q4_K, Q6_K or Q8_0 directly). Only Qwen3-4B and Gemma 4 12B are tested.
- **A model too big for one card:** `--cards 2` (native Windows).

## Example run

These commands, from a clean clone on 2026-12-02 (Qwen3-4B, two RX 9070 XT, native Windows; training on one card): about
6 minutes in all.

| Step | Result |
|---|---|
| make_answers `--check` | 56 written in 2 min, 54 kept |
| train | router 15 s, 12 steps, held-out loss 0.867 -> 0.415 (told the rules: 0.287) |
| build | 4.30 GB |
| compare, study plans (6 prompts) | habits 0.50 -> 1.00, guard 1.0 -> 1.0, tokens 1,167 -> 970 |
| compare, cooking (6 prompts) | habits 0.75 -> 0.75, guard 1.0 -> 1.0, tokens 894 -> 542 |

Cooking did not improve: the base model already shows most of those habits (0.75), so there was little to teach. That is
worth checking before training a topic. Six prompts per topic only show that the steps work; use 40 or more for a result.
