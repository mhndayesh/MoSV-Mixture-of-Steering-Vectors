# Design bible: Qwen3-4B (MoSV, v6.0.1 method) - LOCKED 2026-11-30

> **History.** A record of an earlier generation, true when written. Its commands no longer run on `main`: the code it
> names is at git tag `pre-cleanup-2026-12-01` (up to v6.0.1 on Gemma) or commit `8de5985` (after it). Current method: [QUICKSTART.md](../QUICKSTART.md).

This file locks every choice for Qwen3-4B. The method is v6.0.1's, unchanged: headroom gate, yes/no behavior
checks, tell -> check -> keep, supervised training of small experts, pick on dev, test once. The general laws are in
[TRAINING_BIBLE.md](TRAINING_BIBLE.md) (Method A) and the method's history in [V6_GEMMA.md](V6_GEMMA.md) sections 4-8. Change anything
below only with a new measurement, and write the measurement here.

Owner's rules for this line: v6.0.1 is the recipe (v5 -> v6 -> v6.0.1); v7-v10 are deleted; no reinforcement
learning; one bible per base model.

> **Default training since 2026-12-01 (owner):** `python -m v6_0_1.train --run NAME [--data FILE]`, straight on finished
> answers, no writing stage. Run `vectors_direct` on this bible's 387 answers: 13.2 min, held-out loss 0.4664, experts
> identical to the released ones. The gate and build stages below describe how that data was made;
> their code is archived (last in git at `8de5985`).

## 1. The model

| Item | Locked value | Why |
|---|---|---|
| Base | Qwen3-4B-Instruct-2507, frozen | owner's choice (4B) |
| Shipped file | `<models>/qwen3-4b-steer/Qwen3-4B-Instruct-2507-Q8_0.gguf` + experts -> `<models>/qwen3-4b-steer/qwen4b/<run>_<ckpt>.gguf` (llama.cpp arch `hy_v3`, stock runtime) | owner: Q8 |
| Writer | the same Q8_0 file in llama.cpp (a local Vulkan build), both cards | training data comes from the model that ships |
| Learner | PyTorch, Qwen's own bf16 weights from `<models>/qwen3-4b-steer/hf`, one card (HIP 0), base frozen | llama.cpp cannot train; bf16 is closest to Q8 of what loads, fits (9.9 GB peak), fastest on RDNA4 |
| Selected by | `MOSV_MODEL=qwen4b` before any `python -m v6_0_1.<stage>` (default stays Gemma 4 12B) | `v6_0_1/model.py` |
| Sampling | Qwen's own: temperature 0.7, top-k 20, top-p 0.8, every other sampler off, thinking off | read from `generation_config.json` |

## 2. Experts and router

| Item | Locked value |
|---|---|
| Expert layers | 9, 18, 27 (of 36; the same quarter / half / three-quarter spacing as Gemma's 12 / 24 / 36) |
| Expert shape | `mlp(x) + expert_k(x)` per token (v5 `Steer`); "down" starts at 0, so an untrained expert changes nothing |
| Classes | `none`, `debugging`, `system_design` (none = all-zero expert: the plain model) |
| Router | one linear router per expert layer, top-1 per token |
| **Router file** | **`checkpoints/qwen4b/router.pt`, one per base model, reused by every run.** A run whose topics it already knows loads it; a new topic makes it refit once on all saved texts (`checkpoints/qwen4b/router_texts.jsonl`) and grow. Topics it knows that a run does not train keep their slot with an all-zero expert. `--refit-router` forces a refit. |
| Router fit (2026-11-30) | 56 s; held-out accuracy 98.0 / 98.8 / 98.2 % (layers 9 / 18 / 27); "none" text left alone 96.6 / 98.8 / 97.7 % |

## 3. Data

| Topic | Prompts | Source | Split |
|---|---|---|---|
| debugging | `data_review/v6/debugging/{train,dev}.jsonl`; test = locked 300 (`results/locked_v6.json`) | v6 bug reports | as v6.0.1 |
| system_design | `data_review/v6/system_design/{train,dev,test}.jsonl`: 842 prompts | real questions (Software Engineering Stack Exchange) and the Context of real architecture decision records (GitHub, DRAFT study), both filtered by Haiku twice | 722 / 60 / 60 |

System-design selection (`reports/sort_design_data.py`, `reports/rank_design_data.py`, raw data and sources in
`data_review/system_design_raw/README.md`): pass 1 keeps a real system-level design situation (7,471 -> 3,630,
$1.66); pass 2 scores situation / detail / trade-off 1-5 each and keeps total >= 13 of 15 (3,630 -> 842, $0.84).
ADR prompts are built from the Context only (ADR titles often state the decision). Rejected sources: the old
engineering data (three jobs in one topic, correctness unjudgeable by reading; deleted), overstack (synthetic,
one sentence template, scale gives the label away), syscode (18 distinct problems).

## 4. Rules and checks (`v6_0_1/behaviors.py`)

debugging: unchanged from v6.0.1. system_design (second version):

- Guide: open with one or two plain sentences, no heading, on what the system must do and the facts given (scale,
  load, team, existing parts), or name the missing key fact and the assumption; give 2-3 realistic options; tie each
  option's trade-off to the facts; recommend the simplest that fits, and why; name the main risk and the sign that
  would change the choice.
- Checks: b1 facts / constraints before the design; b2 at least two options; b3 trade-offs tied to the request's
  facts; b4 a risk or a sign to change later. Guard g1: a clear recommendation that fits, nothing contradicting the
  request.
- First version opened 52 of 60 told answers with a heading copied from the rule ("Restating the need:"); the second
  version: 0 of 60.

## 5. Settings

| Stage | Setting |
|---|---|
| Writer | slots 24 (Vulkan0, display) + 32 (Vulkan1); 3,072 tokens per slot; KV q8_0; flash attention on; `-b 4096 -ub 1024`; **`-bs` (sampling on the GPU)**; 2,048 new tokens at most; each answer to a free slot's card |
| Gate | 60 dev prompts per topic; train if told - plain >= 15 points, guard drop <= 10, checker repeat >= 85 % |
| Build | 300 train prompts per topic; 1 plain + 2 told answers; keep the best told answer that finished, passed every guard, passed >= 3 of 4 checks and beat the plain answer; router texts 100 per untrained class |
| Train | 3 epochs, batch 16, lr 1e-3, grad clip 1.0, chunk 4,096 tokens, checkpoint every 25 steps, one card |
| Judge | Claude Haiku (`claude-haiku-5-5`), one answer per call, strict yes/no JSON |

## 6. Speed (measured 2026-11-30)

| What | Measured |
|---|---|
| One card alone, 32 parallel, long answers | 618-886 tok/s (server, streamed / batched-bench) |
| Both cards, CPU sampling | 500 tok/s total: each card halved (the servers copy every slot's 152k-word scores to the host each step) |
| **Both cards, `-bs` (GPU sampling)** | **786 tok/s total** (checked: temperature varies, greedy repeats, a seed repeats) |
| No effect | Q8 vs Q4_K_M (1,057 vs 1,015), CPU threads / polling, streaming (-13 % only) |
| Build (600 prompts x 3 answers + 600 router answers) | about 45 min writing + checks |
| Train (357 examples x 3 epochs, 69 steps) | 14 min, 12 s per step, 9.9 GB peak, no spill |
| Evaluate (dev, 6 topics x 60, base + trained) | about 25 min |

## 7. Results, run `qwen_sd_dbg` (2026-11-30)

Gate (`results/qwen4b_gate.json`): debugging plain 0.13 -> told 0.59; system_design 0.40 -> 0.74; checker repeat
96 % / 94 %. Build (`results/qwen4b_data.json`): kept 174 / 300 debugging (0.12 -> 0.80), 213 / 300 system_design
(0.38 -> 0.86). Training: held-out loss 1.094 (plain) -> 0.466 (target, Qwen told: 0.442): 96.3 % of the gap closed;
expert strength rising in a straight line (0.10 / 0.13 / 0.15 at steps 25 / 50 / 69). Picked: step 69 (best
held-out loss; only checkpoint scored on dev).

Dev, built Q8 GGUF vs plain Qwen, no rules given (`results/qwen4b_eval_dev_qwen_sd_dbg_steer_0069.json`):

| Topic | Behavior | Guard | Tokens | Trained better / worse / same (of 60) |
|---|---|---|---|---|
| debugging | 0.11 -> 0.60 | 0.97 -> 1.00 | 1,532 -> 888 | 56 / 0 / 4 |
| system_design | 0.37 -> 0.65 | 0.63 -> 0.83 | 1,741 -> 1,052 | 44 / 4 / 12 |
| explanation (untrained) | 0.28 -> 0.27 | 0.60 -> 0.60 | 762 -> 754 | 14 / 15 / 31 |
| teaching (untrained) | 0.84 -> 0.79 | 0.50 -> 0.55 | 957 -> 959 | 11 / 22 / 27 |
| story (untrained) | 0.30 -> 0.33 | 0.93 -> 0.93 | 984 -> 1,067 | 17 / 17 / 26 |
| professional_email (untrained) | 0.50 -> 0.47 | 0.97 -> 0.97 | 421 -> 432 | 14 / 17 / 29 |

Better / worse / same = prompts where the trained answer passes more, fewer or the same number of behavior checks as
the base answer to the same prompt. (Corrected 2026-12-02 in both tables: this column used to show one percentage that
counted a tie as half a win; dev 96.7 / 83.3 / 49.2 / 40.8 / 50.0 / 47.5 %, test 97.7 / 79.2 / 41.9 / 50.0 / 54.7 /
41.9 %. The result files still hold it as `trained_wins_pct`.)

Test, once (locked 300 for the v6 topics, 43 each; system_design's own 60; built Q8 GGUF vs plain Qwen;
`results/qwen4b_eval_test_qwen_sd_dbg_steer_0069.json`):

| Topic | Prompts | Behavior | Guard | Tokens | Trained better / worse / same |
|---|---|---|---|---|---|
| **debugging** | 43 | **0.11 -> 0.63** | 1.00 -> 1.00 | 1,438 -> 839 | **41** / 0 / 2 |
| **system_design** | 60 | **0.41 -> 0.68** | 0.70 -> 0.78 | 1,772 -> 1,042 | **43** / 8 / 9 |
| explanation (untrained) | 43 | 0.26 -> 0.23 | 0.58 -> 0.77 | 734 -> 713 | 5 / 12 / 26 |
| teaching (untrained) | 43 | 0.80 -> 0.81 | 0.47 -> 0.40 | 942 -> 923 | 10 / 10 / 23 |
| story (untrained) | 43 | 0.35 -> 0.40 | 0.93 -> 0.93 | 1,045 -> 1,002 | 14 / 10 / 19 |
| professional_email (untrained) | 43 | 0.50 -> 0.44 | 0.98 -> 0.98 | 456 -> 441 | 9 / 16 / 18 |

Compared with the shipped Gemma 4 12B v6.0.1 on the same 43 locked debugging prompts: 0.174 -> 0.442, 29 prompts
better and 2 worse. Qwen3-4B: 0.11 -> 0.63, 41 better and 0 worse. Untrained topics move by up to 0.07 behavior and 0.19 guard in
either direction on 43 prompts (one prompt = 0.023): within noise, no topic falls on both behavior and guard.

## 8. Commands (PowerShell, repo root, `ai-training-rocm-windows` venv, both cards free)

```powershell
$env:MOSV_MODEL = "qwen4b"
python -m v6_0_1.train --run <name> [--data FILE]                  # --reuse-router = checkpoints/qwen4b/router.pt
python -m v6_0_1.evaluate --run <name> --checkpoint steer_XXXX.pt --split dev
python -m v6_0_1.evaluate --run <name> --checkpoint steer_XXXX.pt --split test    # once, for the picked checkpoint
```

Side-by-side PDF of every test answer (base vs trained, each check's verdict):
`python reports/compare_pdf.py --eval-dir data_review/qwen4b/eval --tag test_qwen_sd_dbg_steer_0069 --topics debugging system_design --title "MoSV Qwen3-4B v6.0.1" --out results/qwen4b_test_answers.pdf`
(Edge prints it; 103 prompts, 12.8 MB). The PDF holds locked test prompts, so it is not in git: it is in the model's
Hugging Face repo.

Released 2026-12-01: `MoSV-Qwen3-4B-v6.0.1-Q8_0.gguf` (= `qwen_sd_dbg_steer_0069.gguf`, 4,298,191,552 bytes) at
`huggingface.co/mhndayesh/MoSV-Qwen3-4B-v6.0.1`, in the MoSV collection; card `release/MoSV-Qwen3-4B-v6.0.1/README.md`.

Adding a topic: put its finished answers in a data file and train with `--data`: the router is fitted on that data first. To test
it, add checks in `behaviors.py` and prompts in `data_review/v6/<topic>/{dev,test}.jsonl`.

## 9. Open items

- debugging check b1 ("separates what the report states from guesses") stays low even when told (0.38): the same
  on Gemma.
- system_design check b1 fell when the copied heading was removed (told 0.73 -> 0.33); the keep rule still kept 213.
- Learner from the Q8 GGUF's own weights (not bf16) would match the shipped file exactly: about 1 h of code; not
  needed unless dev shows a PyTorch / llama.cpp gap.
- Training on both cards would save about 7 of 14 minutes; not built.
