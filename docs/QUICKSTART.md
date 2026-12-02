# Make your own MoSV model

From nothing to one GGUF file with your own experts. Follow it once with the small example in `examples/` (two topics:
`cooking` and `study_plan`), then put in your own files.

**Tested on one setup only:** Windows 11, PowerShell, two AMD RX 9070 XT cards (16 GB each), Python 3.12.10, PyTorch
2.13.0 with ROCm 10.0.0, `llama-server` from a Vulkan build of llama.cpp. **Linux, bash and NVIDIA are not tested**; the
notes for them below say so.

You need:

| | |
|---|---|
| Python | 3.12 (tested: 3.12.10) |
| GPU | one card. Qwen3-4B trained on a 16 GB card and peaked at 10.2 GB, so 12 GB may be enough: not tested |
| Disk | about 20 GB for Qwen3-4B: the model folder 7.6 GB, its Q8_0 GGUF 4.3 GB, each model you build 4.3 GB, plus PyTorch |
| `llama-server` | from llama.cpp, see step 2 |
| An Anthropic API key | only for `--check` (Claude Haiku judges the answers). Without it the road still runs |

## 1. Install

```powershell
git clone https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors
cd MoSV-Mixture-of-Steering-Vectors
python -m venv .venv
.venv\Scripts\Activate.ps1          # bash: source .venv/bin/activate
```

**Install PyTorch for your GPU first, by hand.** `requirements.txt` leaves it out on purpose: pip's default build has no
GPU support on Windows.

- **AMD on Windows (tested):** torch `2.13.0+rocm10.0.0` for Python 3.12, with AMD's `rocm` 10.0.0 packages and
  `amd-torch-device-gfx1201` (the RX 9070 XT part). These wheels came from AMD's package index,
  `https://stable.repo.amd.com/rocm/pytorch/whl-next/` and `https://stable.repo.amd.com/rocm/core/whl-next/`. The install
  command that was used is not recorded, so none is given here: follow AMD's ROCm documentation,
  <https://rocm.docs.amd.com>, for PyTorch on Windows with your card.
- **NVIDIA (not tested):** the CUDA build from the selector at <https://pytorch.org/get-started/locally/>.

Then:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"    # must end with True
pip install -r requirements.txt
python -m pytest                    # no GPU, no API call; 59 tests on the tested machine
```

The tests put your `MOSV_MODEL`, `mosv.toml` and `topics.toml` aside (`tests/conftest.py`), so they also pass after the
steps below.

## 2. llama.cpp

llama.cpp writes the training answers and runs the finished model. You need its `llama-server`, from a llama.cpp that
has the `hy_v3` architecture (Qwen3 with expert layers) and the `gemma4` architecture.

- **Read in the source:** upstream llama.cpp, <https://github.com/ggml-org/llama.cpp>, at commit `abca692` (2026-11-25)
  has both, with the expert-layer tensors this repo writes (`src/models/hy-v3.cpp`, `src/models/gemma4.cpp`). Use that
  commit or a later one.
- **What was run:** every answer in this repo was written by `llama-server` from one prebuilt Windows Vulkan build of a
  llama.cpp fork. An upstream build was **not run** with these files.
- Build or download llama.cpp for your GPU as its own README says: Vulkan for AMD (tested), CUDA for NVIDIA (not tested).
- `llama-server --list-devices` prints your cards' names, such as `Vulkan0` or `CUDA0`. You need one in step 4.

Writing the GGUF needs llama.cpp's `gguf` Python package. Two ways:

- `pip install -r requirements.txt` installs `gguf` from PyPI. This was **not** what the tested setup used.
- The tested setup pointed `[tools] gguf_py` in `mosv.toml` at the `gguf-py` folder of the llama.cpp checkout (step 4).

## 3. The model files

Qwen3-4B needs two things: the Hugging Face folder (PyTorch trains on it) and a Q8_0 GGUF (llama.cpp writes the answers
with it, and it becomes your model). Q8_0 is the 8-bit way a GGUF stores the weights.

```powershell
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/qwen3-4b/hf
```

The GGUF must be at `models/qwen3-4b/Qwen3-4B-Instruct-2507-Q8_0.gguf` and its architecture must be `qwen3`: the build
step stops on any other. Make it from the folder with llama.cpp's converter:

```powershell
python llama.cpp/convert_hf_to_gguf.py models/qwen3-4b/hf --outtype q8_0 --outfile models/qwen3-4b/Qwen3-4B-Instruct-2507-Q8_0.gguf
```

Run the converter in **its own venv**. Its requirements file, `llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`,
pins a CPU build of PyTorch and an older `transformers`, which would replace the ones you installed in step 1. This
command was not run for this guide; the flags are read from the converter at commit `abca692`.

## 4. Settings: `mosv.toml`

```powershell
Copy-Item mosv.example.toml mosv.toml       # bash: cp mosv.example.toml mosv.toml
```

Edit `mosv.toml` (it is not in git). Use forward slashes. Relative paths start at the repo root.

| Setting | What to put |
|---|---|
| `[tools] llama_server` | the path of your `llama-server` (add `.exe` on Windows) |
| `[tools] gguf_py` | optional: the `gguf-py` folder of your llama.cpp checkout, instead of the PyPI `gguf` |
| `[tools] api_key_file` | optional: a file that holds your Anthropic key, instead of the variable below |
| `[writer] cards`, `ports` | the card name from `--list-devices` and a free port, one of each per card |
| `[models.qwen4b]` | `hf` and `base_gguf` from step 3; `gguf_dir` is where built models go by default |

Then pick the model and, for `--check`, give the key. Do this in every new shell:

```powershell
$env:MOSV_MODEL = "qwen4b"                  # bash: export MOSV_MODEL=qwen4b
$env:ANTHROPIC_API_KEY = "sk-ant-..."       # bash: export ANTHROPIC_API_KEY=...   (only for --check)
```

**`MOSV_MODEL` must be set.** Without it the code picks `gemma`, the setup of an older released model, and stops when
its files are not there. The names are `qwen4b`, `gemma12b` (see [Gemma 4 12B](#gemma-4-12b)) and any model you add
to `mosv.toml`.

## 5. Say what to teach: `topics.toml`

```powershell
Copy-Item examples/topics.toml topics.toml  # bash: cp examples/topics.toml topics.toml
```

Each topic has **rules** (the habits, told to the model when it writes the training answers), **checks** (yes/no
questions, yes = the habit is there) and **guards** (yes/no questions that must not get worse).

- Teach **how** to answer, something the model can already do when told. Experts do not add facts or skill.
- Use few topics that do not overlap. If you would often say "both", merge them
  ([why](ROUTER_PIPELINE.md#how-to-make-data-in-groups)).
- A rule must fit every prompt of its topic. A habit that shows in only two thirds of the answers is learned weakly.
- A topic cannot be named `none` or take the name of a built-in topic such as `debugging`.

## 6. Your prompts

Three files, one JSON object per line. The example's files are in `examples/`.

| File | Each line | How many |
|---|---|---|
| `prompts_train.jsonl` | `{"topic", "prompt"}`: real questions | at least 25 per topic to try it, 100-300 for a real model |
| `prompts_test.jsonl` | `{"topic", "prompt"}`: never used for training | 40 or more per topic for a real result |
| `everyday.jsonl` | `{"prompt"}`: anything else, what the experts must leave alone | 50 to try it, thousands for a real model |

The example has 28 training prompts and 6 test prompts per topic, and 50 everyday prompts.

## 7. Make the answers

```powershell
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
```

The base model answers each prompt while it is told the topic's rules.

- Kept without `--check`: every answer that finished by itself. Then read some yourself.
- Kept with `--check`: answers that also pass every guard and at least three quarters of the checks. Claude Haiku
  judges, so it needs the key from step 4. The cost of this step was not measured; labeling 24,152 questions with the same model cost
  $2.78 ([ROUTER_PIPELINE.md](ROUTER_PIPELINE.md)).
- A topic needs 20 kept answers to be trained.
- A rerun writes only what is missing. `data/answers.raw.jsonl` holds every answer, `data/answers.checks.jsonl` the verdicts.

## 8. Train

```powershell
python -m mosv.train --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
```

It first fits the router, then trains the experts. `--none` is the file of everyday prompts: the router learns to send
them to no expert. `--torch-hip 1` trains on the second card (default: `0`).

Everything is printed and saved in `checkpoints/qwen4b/my_first/log.jsonl`, one line per event:

| Event | Read | Meaning |
|---|---|---|
| `start` | `kept`, `train`, `held_out` | answers per topic; how many train and how many are held out to measure |
| `router` | `held_out_accuracy` -> layer -> `prompt` / `answer` -> class | share of held-out tokens sent to the right expert, for prompt tokens and for answer tokens. `null` = no such text |
| `levels` | `base_ce`, `teacher_ce` | loss of the plain model on the held-out answers; the same when it is told the rules. Lower is better |
| `step` | `loss`, `seconds`, `peak_gb` | one optimizer step |
| `eval` | `val_ce`, `gap_closed` | loss with the experts on. It must be **below `base_ce`**. `gap_closed` = how far it got from `base_ce` (0) to `teacher_ce` (1) |
| `done` | `best_step`, `best_val_ce` | the checkpoint that `mosv.build` takes |

- An `eval` comes every 25 steps and at the end (`--eval-every`). A short run has only one, so compare it with
  `base_ce`, not with an earlier `eval`.
- A class under about 0.8 in `router`: more data for it, or topics that overlap.
- In the example run below the router sent only 0.60-0.67 of the held-out `cooking` prompt tokens to the cooking expert
  (answer tokens: 1.00). That is under the 0.8 mark. With 28 prompts per topic and 10 held-out texts the number is rough,
  and it means the cooking expert misses part of each cooking prompt. A real model needs more prompts.

## 9. Build, compare, use

```powershell
python -m mosv.build --run my_first --out data/my_model.gguf
python -m mosv.compare --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

`build` runs on the CPU. `compare` lets the base model and your model answer the test prompts, plain, with no rules told.
`data/report.md` holds every answer of both models. `data/report.json` holds the numbers per topic:

| Field | Meaning |
|---|---|
| `behavior_base`, `behavior_mosv` | share of the topic's checks passed (with `--check`) |
| `guard_base`, `guard_mosv` | share of the guards passed (with `--check`) |
| `better`, `worse`, `same` | prompts where your model passes more, fewer or as many checks as the base model |
| `tokens_base`, `tokens_mosv` | mean answer length |
| `cut_off_base`, `cut_off_mosv` | answers that did not finish within 2,048 tokens |

**Read the answers.** The checks measure the habits you taught, not whether the facts are right.

Run the model with the base model's recommended sampling. For Qwen3-4B, every sampler written out because
`llama-server` turns some on by itself:

```powershell
llama-server -m data/my_model.gguf -ngl 99 -fa on --jinja --temp 0.7 --top-k 20 --top-p 0.8 --min-p 0 --typical 1.0 --repeat-penalty 1.0 --presence-penalty 0 --frequency-penalty 0 --top-nsigma -1 --xtc-probability 0 --dry-multiplier 0
```

The GGUF uses llama.cpp's `hy_v3` architecture (Qwen3) or `gemma4` (Gemma 4). LM Studio, a desktop app that runs GGUF
files, was tested with an older MoSV file only (v4, same `hy_v3` architecture): not tested with files from this guide.

## Example run

The steps above with the example files, from a clean clone on 2026-12-02: Qwen3-4B, training on one RX 9070 XT, about
6 minutes in all. It was made at commit `3c23ef9`, before the package was renamed to `mosv/`: the same steps under the
old package name (`v6_0_1` in place of `mosv` in each command). It has **not been rerun since the rename**. The answers
were written by the fork build of `llama-server` named in step 2.

| Step | Result |
|---|---|
| make_answers `--check` | 56 written in about 2 min, 54 kept (27 per topic) |
| train: router | 94 texts fitted, 10 held out, 15 s. Held-out prompt tokens right: `none` 1.00, `study_plan` 1.00, `cooking` 0.60-0.67 |
| train: experts | 50 answers, 4 held out, 12 steps, 9.5-10.1 GB. `base_ce` 0.867 -> `val_ce` 0.415 (`teacher_ce` 0.287, `gap_closed` 0.78) |
| build | 4.30 GB |
| compare, `study_plan` (6 prompts) | behavior 0.50 -> 1.00, 6 better / 0 worse / 0 same, guard 1.0 -> 1.0, tokens 1,167 -> 970 |
| compare, `cooking` (6 prompts) | behavior 0.75 -> 0.75, 1 better / 2 worse / 3 same, guard 1.0 -> 1.0, tokens 894 -> 542 |

Cooking did not improve: the base model already shows most of those habits (0.75), so there was little to teach. Check
that before you train a topic. Six prompts per topic only show that the steps work; use 40 or more for a result.

## Gemma 4 12B

The same steps with `gemma12b`. It trains on **Google's own 4-bit file**, the same weights it ships with: they stay
packed on the card and are unpacked layer by layer while computing.

```powershell
hf download google/gemma-4-12B-it --exclude "*.safetensors" --local-dir models/gemma4-12b/hf
hf download google/gemma-4-12B-it-qat-q4_0-gguf gemma-4-12b-it-qat-q4_0.gguf --local-dir models/gemma4-12b-qat
$env:MOSV_MODEL = "gemma12b"                # bash: export MOSV_MODEL=gemma12b
```

- The first folder is only read for its config and tokenizer, so the weights are left out. The GGUF is 7.0 GB.
- If Hugging Face refuses a download, accept the model's terms on its page and log in with `hf auth login`.
- Measured on one RX 9070 XT in a short test run (7 steps, 16 answers per step,
  `checkpoints/gemma12b/smoke/log.jsonl`, not in git): 13.9-29.2 s per step, 10.7-11.3 GB. Qwen3-4B for comparison:
  about 11 s per step, 10.2 GB (60 steps).
- PyTorch with the packed file picked the same next word as llama.cpp with that file for 626 of 640 words (97.8 %).
  Measured once; not saved as a result file.
- The built-in writer setting for `gemma12b` passes `--no-mmap` to `llama-server`. Upstream llama.cpp at commit
  `abca692` has `--load-mode` instead. If your `llama-server` refuses `--no-mmap`, set
  `server_flags = ["--load-mode", "none"]` under `[models.gemma12b]` in `mosv.toml`. Not tested.
- No Gemma 4 12B model made this way is released yet.

## Going further

- **A bigger router** from thousands of labeled texts: `--router-data FOLDER`, where the folder holds `train.jsonl` and
  `held.jsonl` with rows `{"label", "prompt"}` and an optional `"answer"`. Two rules:
  the files must contain rows labeled `none`, and every topic name in `--data` must be a label in them. `--none` is then
  not needed. A full worked example: [ROUTER_PIPELINE.md](ROUTER_PIPELINE.md).
- **Answers you already have** (any source): skip step 7 and give `--data` a file of `{"topic", "prompt", "answer"}`
  lines. The experts learn what the answers contain, so filter them first.
- **Another model:** add a `[models.NAME]` section to `mosv.toml` (families `qwen3` and `gemma4`; `packed = true` trains
  on a Gemma 4 GGUF in Q4_0, Q4_K, Q6_K or Q8_0). Only Qwen3-4B and Gemma 4 12B in Q4_0 were trained.
- **A model too big for one card:** `--cards 2` puts whole layers on each of two cards. It makes the model fit; it is
  slower than one card. Tested on native Windows only, and refused under WSL.
- **The same run again:** `--reuse-router FILE` skips the router step and takes a saved `router.pt`.
