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
| An Anthropic API key | for the gate (step 7) and for `--check`: Claude Haiku judges the answers. Without it the other steps still run |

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
python -m pytest                    # no GPU, no API call; 74 tests on the tested machine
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

Then pick the model and give the key (for the gate and `--check`). Do this in every new shell:

```powershell
$env:MOSV_MODEL = "qwen4b"                  # bash: export MOSV_MODEL=qwen4b
$env:ANTHROPIC_API_KEY = "sk-ant-..."       # bash: export ANTHROPIC_API_KEY=...   (for the gate and --check)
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
- Step 7 measures what the rules do to the answers before anything is trained on them.

## 6. Your prompts

Three files, one JSON object per line. The example's files are in `examples/`.

| File | Each line | How many |
|---|---|---|
| `prompts_train.jsonl` | `{"topic", "prompt"}`: real questions | at least 25 per topic to try it, 100-300 for a real model |
| `prompts_test.jsonl` | `{"topic", "prompt"}`: never used for training | 40 or more per topic for a real result |
| `everyday.jsonl` | `{"prompt"}`: anything else, what the experts must leave alone | 50 to try it, thousands for a real model |

The example has 28 training prompts and 6 test prompts per topic, and 50 everyday prompts.

## 7. Check the rules first: the gate

```powershell
python -m mosv.gate --prompts examples/prompts_train.jsonl --out data/answers_gate
```

This command is for trying rules before any training answer is written (in the method's own count this is step 0).
You do not have to run it by hand: step 8 runs the same gate by default and writes no training answers for a topic
that fails. On some of your **training** prompts, never test prompts, the base model answers twice: plain, and told
the topic's rules. Claude Haiku judges both with the topic's checks and guards, so the gate needs the key from step 4.

- **A topic passes** when, from plain to told, the share of checks passed rises by at least 0.10 (the habits rise)
  and the share of guards passed falls by at most 0.05 (the guard holds).
- **Why:** the experts copy the told answers. What the rules cost there, the trained model costs too. Measured on
  Gemma 4 12B, on the same 40 training prompts per topic, guard passes plain -> told: security 37 -> 34,
  explanation 30 -> 25, performance 31 -> 27, professional email 31 -> 31
  ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-10 and F-12, `../TICKETS.md` T-006). That model was trained before the gate
  existed.
- **Prompts of different kinds: give each a `"group"`.** A line of the prompts file may carry an optional `"group"`,
  the prompt's source or form: `{"topic", "prompt", "group"}`. The gate then reports each group, and a topic also
  fails when one group loses the guard: it falls by more than 0.05 and on at least 2 answers. Why: an average over
  different kinds of prompts can hide a loss. Gemma's email rules helped real-user requests (guard 11 -> 13 of 19)
  and hurt template requests (20 -> 18 of 21). Mixed, the guard read 78 % -> 78 % and the topic passed. The trained
  model then lost the guard on a test of template prompts only (42 -> 34 of 43). With the two groups named, the same
  answers fail the gate (F-12).
- It prints one line per topic: `PASS` or `FAIL`, then habits and guard, plain -> told. Under it one line per group,
  with `LOSES THE GUARD` where a group does.
- `data/answers_gate.json` holds the numbers, `data/answers_gate.answers.jsonl` the answers,
  `data/answers_gate.checks.jsonl` the verdicts.
  A rerun writes only what is missing.
- `--per-topic N`: prompts per topic, picked at random with a fixed seed (default 40; a topic with fewer gives all it
  has). `--card Vulkan0`: write on that card only.
- **A topic that fails:** rewrite its rules and gate again, or leave the topic out. This command only reports. Step 8
  runs the same gate and acts on the result. With `--out data/answers_gate` (the name of step 8's `--out` plus
  `_gate`) step 8 finds these answers and verdicts and writes none of them twice.
- One judge and 40 prompts make a result near the limit rough. Measured on Qwen3-4B, seven topics, 40 prompts each:
  five passed; `explanation` failed (guard 0.65 -> 0.48) and `story` failed (guard 0.93 -> 0.78), but the trained
  model's `story` guard did not fall on the test (T-006). Use more prompts before you drop a topic.

## 8. Make the answers

```powershell
python -m mosv.make_answers --prompts examples/prompts_train.jsonl --out data/answers.jsonl --check
```

The base model answers each prompt while it is told the topic's rules.

- **With `--check` the gate of step 7 runs first, by default.** On 40 prompts per topic (`--gate-prompts N`) the model
  also answers plain. A topic whose rules fail the gate gets **no training answers**: the command prints
  `gate: no training answers for '<topic>'` and goes on with the other topics. If every topic fails it stops.
- The gate's numbers go to `data/answers_gate.json` (`<out>_gate.json`). The told answers it wrote are reused as
  training answers, not written twice.
- `--no-gate` writes answers for every topic without the gate. Use it only when you know what the rules cost.
- Without `--check` nothing is judged, so nothing is gated, and the command prints that.
- A `"group"` in the prompts file is read here too: groups are gated apart (step 7).
- Kept without `--check`: every answer that finished by itself. Then read some yourself.
- Kept with `--check`: answers that also pass every guard and at least three quarters of the checks. Claude Haiku
  judges, so it needs the key from step 4. The cost of this step was not measured; labeling 24,152 questions with the same model cost
  $2.78 ([ROUTER_PIPELINE.md](ROUTER_PIPELINE.md)).
- A topic needs 20 kept answers to be trained.
- A rerun writes only what is missing. `data/answers.raw.jsonl` holds every answer, `data/answers.checks.jsonl` the verdicts.
- Why the gate and not only the keep rule: keeping single answers that pass the guard does not remove what the rules
  cost. It picks the prompts where the style happened to fit, and the model learns the style and uses it on every
  prompt ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-12).

## 9. Train

```powershell
python -m mosv.train --run my_first --data data/answers.jsonl --none examples/everyday.jsonl
```

It first fits the router, then trains the experts (the trainer calls them step 1 and step 2).

- **The router** is fitted on the run's own training answers, each labeled with its topic, and on the everyday prompts
  of `--none`: it learns to send those to no expert. Prompt tokens and answer tokens get separate class weights so
  prompt-only `--none` rows do not starve `none` on answer tokens ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-14). The fit
  scales each layer's inputs to size 1 and folds the scale into the saved router, so llama.cpp needs nothing new.
  `--router-in-ram` keeps the sampled hidden states in system RAM (`MemStore`) instead of writing temporary disk shards;
  `--router-per-class N` caps large classes while keeping rows with answers first.
- **After the router fit** the trainer prints `router: WEAK layer L prompt|answer CLASS: N%` for every class that is
  routed right less than half the time at a layer. No such line is the good case. If one shows, stop the run and fix
  the data first: at that layer most tokens of that class go to the wrong place.
- **The experts** then train with that router picking. It does not change in this step. `--weight-decay` (default 0.01)
  and per-expert Frobenius norm bounds on Qwen3 (`Steer.clamp_norms_`, [LOCKED_FIXES.md](LOCKED_FIXES.md) F-13) keep
  multi-thousand-step runs from growing cubically and suppressing the stop token.
- `--torch-hip 1` trains on the second card (default: `0`).
- `--memory-share` (default 0.90) is the share of the card's memory the run may take. Past it the run stops instead of
  spilling into system RAM. Give less on the card that drives the display, where other programs hold memory too:
  0.70 was used there ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-8).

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
- The router tune (step 10) adds one more line, `router_tune`.
- In the example run below the router sent only 0.60-0.67 of the held-out `cooking` prompt tokens to the cooking expert
  (answer tokens: 1.00). That is under the 0.8 mark. With 28 prompts per topic and 10 held-out texts the number is rough,
  and it means the cooking expert misses part of each cooking prompt. A real model needs more prompts.

## 10. Tune the router

```powershell
python -m mosv.train --run my_first --data data/answers.jsonl --none examples/everyday.jsonl --tune-router
```

Optional, and part of the full method (the trainer calls it step 3). Give the same `--run`, `--data` and `--none` (or
`--router-data`) as in step 9.

- **Why:** each token is routed again at each of the three expert layers. The second and third layer read states that
  the experts before them have already changed. Their routers were fitted on the plain model, so they decide on data
  they were not fitted on.
- **What it does:** the routers of the second and third expert layer are fitted again, one after the other, while the
  trained experts act. Each is fitted on the states the layers before it then produce. The first expert layer reads
  the plain model either way and is left alone. The experts do not change.
- **A layer keeps its earlier router** when that one routes the held-out texts as well or better (mean over the
  classes). So a new router is taken only when it routes those texts better by that mean; a single class can still
  fall.
- It takes the run's best checkpoint. Another one: `--tune-router FILE`, a checkpoint in the run folder such as
  `steer_0050.pt`.
- It writes `steer_tuned.pt` (the same experts with the tuned routers) and `router_tuned.pt` into the run folder, and
  a `router_tune` line into `log.jsonl`:

| Read | Meaning |
|---|---|
| `before`, `after` | measured with the experts on, on the held-out texts: `held_out_accuracy` per layer, as in `router` |
| `layers_agree` (in both) | share of tokens that all three layers send to the same expert |
| `layers_agree_and_right` (in both) | share of tokens that all three layers send to the right expert |
| `kept` | per tuned layer: `fitted` = the new router was taken, `earlier` = the router of step 9 stayed |

- **Time:** it reads the router's texts again once for each tuned layer, so plan for about two more router fits.
- **What it gained so far: little.** Measured on two Qwen3-4B runs and one Gemma 4 12B run
  ([numbers](ROUTER_PIPELINE.md#the-router-tune-step-8)). The two final runs:
  - Qwen3-4B: at the two tuned layers the mean share of held-out tokens routed right rose by under 1 point (90.3 %
    to 91.1 % and 89.8 % to 90.4 %). The test: 223 / 9 / 54 before and 218 / 9 / 59 after, better / worse / same of
    286 prompts. 3,206 s (`results/mosv_qwen3_4b.json`).
  - Gemma 4 12B: layer 24 kept its earlier router, layer 36 moved from 88.6 % to 89.1 %. The test: 186 / 29 / 71
    before and 186 / 20 / 80 after. 9,678 s (`results/mosv_gemma4_12b.json`).
  - It is optional insurance, not a measured gain, and it is not cheap: the experts' training of the same runs took
    about 1,167 s and 4,620 s (steps times the median step time). On the example files: not run.

## 11. Build, compare, use

```powershell
python -m mosv.build --run my_first --out data/my_model.gguf
python -m mosv.compare --model data/my_model.gguf --prompts examples/prompts_test.jsonl --out data/report --check
```

- `build` runs on the CPU. As written it takes the best checkpoint of step 9. After the tune of step 10, name the tuned
  one: `python -m mosv.build --run my_first --checkpoint steer_tuned.pt --out data/my_model.gguf`.
- `compare` lets the base model and your model answer the test prompts, plain, with no rules told. `--card Vulkan0`
  writes them on that card only, so the other card can train meanwhile.

`data/report.md` holds every answer of both models. `data/report.json` holds the numbers per topic:

| Field | Meaning |
|---|---|
| `behavior_base`, `behavior_mosv` | share of the topic's checks passed (with `--check`) |
| `guard_base`, `guard_mosv` | share of the guards passed (with `--check`) |
| `guard_fell` | `true` when your model passes the guard on clearly fewer answers than the base model: at least 2 answers and 5 % of the topic's prompts (with `--check`). `compare` then prints `GUARD FELL on <topic>`: check that topic's rules with the gate, on prompts like these |
| `better`, `worse`, `same` | prompts where your model passes more, fewer or as many checks as the base model |
| `tokens_base`, `tokens_mosv` | mean answer length. An answer stopped for looping has no token count and is left out |
| `cut_off_base`, `cut_off_mosv` | answers that did not finish by themselves: cut at 2,048 tokens, or stopped for looping |

**Read the answers.** The checks measure the habits you taught, not whether the facts are right.

One result file for the model, numbers only, no prompts and no answers, from the run's log and the report:

```powershell
python -m mosv.summary --run my_first --report data/report --model data/my_model.gguf --out data/my_model.json
```

`--model` records the tested file's name, size and sha256. If you also compared the tuned model, add its report and
file with `--tuned-report` and `--tuned-model`.

Run the model with the base model's recommended sampling. For Qwen3-4B, every sampler written out because
`llama-server` turns some on by itself:

```powershell
llama-server -m data/my_model.gguf -ngl 99 -fa on --jinja --temp 0.7 --top-k 20 --top-p 0.8 --min-p 0 --typical 1.0 --repeat-penalty 1.0 --presence-penalty 0 --frequency-penalty 0 --top-nsigma -1 --xtc-probability 0 --dry-multiplier 0
```

The GGUF uses llama.cpp's `hy_v3` architecture (Qwen3) or `gemma4` (Gemma 4). LM Studio, a desktop app that runs GGUF
files, was tested on Windows with Qwen3 `hy_v3` files (v4 and the 2026-12-06 8-class Story model; requires a runtime
build that includes `hy_v3`).

## Example run

The steps above with the example files, from a clean clone on 2026-12-02: Qwen3-4B, training on one RX 9070 XT, about
6 minutes in all. It was made at commit `3c23ef9`, before the package was renamed to `mosv/`: the same steps under the
old package name (`v6_0_1` in place of `mosv` in each command). It has **not been rerun since the rename**. The answers
were written by the fork build of `llama-server` named in step 2.

It was also made before the gate (step 7), the scaled router fit (step 9) and the router tune (step 10) existed. None
of the three is in these numbers; what a run with them gives on these files is not measured.

| Step | Result |
|---|---|
| make_answers `--check` | 56 written in about 2 min, 54 kept (27 per topic) |
| train: router | 94 texts fitted, 10 held out, 15 s. Held-out prompt tokens right: `none` 1.00, `study_plan` 1.00, `cooking` 0.60-0.67 |
| train: experts | 50 answers, 4 held out, 12 steps, 9.5-10.1 GB. `base_ce` 0.867 -> `val_ce` 0.415 (`teacher_ce` 0.287, `gap_closed` 0.78) |
| build | 4.30 GB |
| compare, `study_plan` (6 prompts) | behavior 0.50 -> 1.00, 6 better / 0 worse / 0 same, guard 1.0 -> 1.0, tokens 1,167 -> 970 |
| compare, `cooking` (6 prompts) | behavior 0.75 -> 0.75, 1 better / 2 worse / 3 same, guard 1.0 -> 1.0, tokens 894 -> 542 |

Cooking did not improve: the base model already shows most of those habits (0.75), so there was little to teach. Check
that before you train a topic: the gate (step 7) now does, but it did not exist for this run. Six prompts per topic
only show that the steps work; use 40 or more for a result.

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
- MoSV-Gemma-4-12B was made this way and is released: <https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B>
  ([card](../release/MoSV-Gemma-4-12B/README.md)).

## Going further

- **A bigger router** from thousands of labeled texts: `--router-data FOLDER`, where the folder holds `train.jsonl` and
  `held.jsonl` with rows `{"label", "prompt"}` and an optional `"answer"`. Two rules:
  the files must contain rows labeled `none`, and every topic name in `--data` must be a label in them. `--none` is then
  not needed. A full worked example: [ROUTER_PIPELINE.md](ROUTER_PIPELINE.md).
  - Give `--router-data` in the same command as `--data`. The router then also reads the run's own answers
    ([why](ROUTER_PIPELINE.md#the-order-to-use-now)).
  - Check on a sample before a fit of hours: `--router-sample N` fits the router on a random N of its texts (and
    checks on N/4 held-out ones). `--router-per-class N` caps each class at N texts while keeping answered rows first,
    and `--router-in-ram` keeps the sampled hidden states in RAM instead of writing `router_cache/` shards to disk. Read
    the `router: WEAK` lines it prints.
- **Answers you already have** (any source): skip steps 7 and 8 and give `--data` a file of
  `{"topic", "prompt", "answer"}` lines. The experts learn what the answers contain, so filter them first (strip chat
  preambles and preserve paragraph/line breaks), and include answered `none` controls when `--data` is large
  ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-13, F-14).
- **Another model:** add a `[models.NAME]` section to `mosv.toml` (families `qwen3` and `gemma4`; `packed = true` trains
  on a Gemma 4 GGUF in Q4_0, Q4_K, Q6_K or Q8_0). Only Qwen3-4B and Gemma 4 12B in Q4_0 were trained.
- **A model too big for one card:** `--cards 2` puts whole layers on each of two cards. It makes the model fit; it is
  slower than one card. Tested on native Windows only, and refused under WSL. `--memory-share` caps the first card only.
- **The same run again:** `--reuse-router FILE` skips the router step and takes a saved `router.pt`. A router saved by
  a `--router-only` run has not read this run's answers ([what that cost](ROUTER_PIPELINE.md#the-order-to-use-now)).
