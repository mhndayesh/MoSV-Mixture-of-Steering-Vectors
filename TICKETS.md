# Tickets

Open work that spans sessions. A closed ticket is deleted from this file; the commit history keeps it.

## T-001 New paper, from scratch, with new charts (done, 2026-12-02)

`paper/mosv.md` is written again from scratch for the current method, with both current models side by side
(MoSV-Qwen3-4B and MoSV-Gemma-4-12B, 7 topics each). Six result charts (F1-F6) and five diagrams (D1-D5) in
`paper/figures/` are made by `paper/make_figures.py`: the charts from the two result files only, the diagrams from
what the code does. A script checked 612 table numbers against those files: 0 mismatches. The older papers
and the RL-era charts stay in `paper/archive/`.

Still open: the audit figures that are in no tracked file (verdict flip rate, strict scores, shared-opening counts)
are stated in words only.

## T-002 Tune the routers with the experts on (done, 2026-12-02)

Built (`python -m mosv.train ... --tune-router`, `docs/ROUTER_PIPELINE.md`) and measured on both current models.
Numbers: `results/mosv_qwen3_4b.json` and `results/mosv_gemma4_12b.json` (`router_tune`, `test`,
`test_after_router_tune`). The layer means are computed from the per-class numbers: 8 classes, prompts and answers
together.

| | Qwen3-4B | Gemma 4 12B |
|---|---|---|
| Tuned layers, `kept` | 18 `fitted`, 27 `fitted` | 24 `earlier` (the new router was not better), 36 `fitted` |
| Texts, fitted / held out | 79,217 / 9,008 | 79,367 / 9,044 |
| Time | 3,206 s | 9,678 s |
| Held-out tokens routed right with the experts on, before -> after | layer 18: 90.3 % -> 91.1 %; layer 27: 89.8 % -> 90.4 % | layer 24: 90.1 % -> 90.1 % (router kept); layer 36: 88.6 % -> 89.1 % |
| All three layers pick the same expert (`layers_agree`) | 0.8605 -> 0.8581 | 0.7760 -> 0.7535 |
| All three layers pick the right expert (`layers_agree_and_right`) | 0.8264 -> 0.8330 | 0.7407 -> 0.7354 |
| Test, better / worse / same of 286 | 223 / 9 / 54 -> 218 / 9 / 59 | 186 / 29 / 71 -> 186 / 20 / 80 |
| Test, guard passes of 286 (base) | 227 -> 227 (206) | 231 -> 241 (252) |

Conclusion: a small effect on both models. No tuned layer gained 1 point of routing accuracy, the three layers did
not agree more often afterwards, and on Gemma the share of tokens that all three layers route right fell slightly.
The test results before and after are within the noise of one judging round, so no gain is shown. The step stays
optional insurance, not a gain. It is not cheap: 3,206 s and 9,678 s, against about 1,167 s and 4,620 s for the
experts' training of the same runs (steps times the median step time in the result files).

The between-layers gap that this ticket was opened for is small. The same routers measured with the experts off
(`router.held_out_accuracy`) and on (`router_tune.before`), mean per layer: Qwen layer 18 91.0 % and 90.3 %, layer 27
89.8 % and 89.8 %; Gemma layer 24 90.4 % and 90.1 %, layer 36 88.8 % and 88.6 %. The two measurements do not use
exactly the same held-out texts (Gemma: 9,014 and 9,044), so read them as close, not as equal.

Not done: a second expert round with the tuned routers, and fitting the routers live from a hook without the disk
cache. With an effect this small neither looks worth it.

## T-003 New training method: routers and experts in one run (open, 2026-12-02)

Train both together so the routers always see the current experts: each step mixes a router batch (labeled texts,
label loss on the hidden states) and an expert batch (answers, cross-entropy). Ends the round-by-round order of T-002
and becomes the repo's default if it matches or beats it. Needs: mixed batches (78k router texts vs ~1k answers), a
test that it equals the two-step result on a small run.

## T-004 Docs: record the training order and the between-layers point (done, 2026-12-06)

Done on 2026-12-02 for `README.md`, `docs/QUICKSTART.md`, `docs/ROUTER_PIPELINE.md` and `docs/README.md`: the gate
before the answers, the router fitted with the run's own answers, the experts, the router tune (`--tune-router`) with
what it measured on Qwen3-4B, and the point that every token is routed again at each expert layer.

Completed on 2026-12-06:

- Added pointers to the current training order in `docs/history/REFERENCE.md` (section 6.4), `docs/history/TRAINING_BIBLE.md`
  (section 6) and `docs/history/V6_GEMMA.md` (section 8), keeping the v6.0.1 statements intact as historical facts.
- Recorded the three architectural constraints in `docs/ROUTER_PIPELINE.md` (under *Memory*) and `paper/mosv.md`
  (section 2.1): why a router cannot be trained from answer cross-entropy alone (hard top-1 has zero gradient and soft
  unlabelled routing collapses), why Gemma's shared `w2` requires joint training while Qwen3 bounds each expert's
  Frobenius norms via `Steer.clamp_norms_` (`F-13`), and the label-routing option kept for `T-003`.

## T-005 Results and claims come from the current models only (open, 2026-12-02)

The headline numbers in the README and the docs used to come from older models (v6.0.1 Gemma and Qwen, the Coder).
Plan: train both base models with the current method, then state the claims on those.

Done, 2026-12-02:

- Both models are trained and tested: same method, same data pools (one exception: for debugging, story and teaching Qwen was given only the prompts of Gemma's 674 older kept answers), same 286 held-out test prompts, seven topics each,
  strict counts (better / worse / same), unfinished answers reported, one tracked result file per model.
- Qwen3-4B, run `all7d` (`results/mosv_qwen3_4b.json`): 933 training answers; final test 218 / 9 / 59 better / worse /
  same; guard passes 206 -> 227 of 286.
- Gemma 4 12B, run `g_all7b` (`results/mosv_gemma4_12b.json`): 1,282 training answers; final test 186 / 20 / 80; guard
  passes 252 -> 241 of 286. It passes the guard less often than its base.
- `README.md` ("Results so far"), `docs/README.md`, `results/README.md` and `docs/LOCKED_FIXES.md` quote these files.
  The older models stay as history, marked as earlier versions of the method.
- Both models are published on Hugging Face, 2026-12-02, and are in the MoSV collection: `mhndayesh/MoSV-Qwen3-4B`
  (`MoSV-Qwen3-4B-Q8_0.gguf`, tested as `all7d_steer_tuned.gguf`, same file) and `mhndayesh/MoSV-Gemma-4-12B`
  (`MoSV-Gemma-4-12B-QAT-Q4_0.gguf`, tested as `g_all7b_steer_tuned.gguf`, same file). They were published as
  trained, before the rules are settled (T-006).
- The model cards are final: `release/MoSV-Qwen3-4B/README.md` and `release/MoSV-Gemma-4-12B/README.md`, with the
  published file names and the Hugging Face links.
- The paper (T-001) quotes these results and their limits.

Still open:

- **The rules** (T-006): the three rule sets, then the topics that change are retrained and tested
  again. The numbers above are of the models as trained before the gate existed.
- **Limits stated without their counts.** Four findings of the audit are in the docs in words only, because no tracked
  file holds their numbers: how often a single verdict flips between two near-identical checkpoints, the strict score
  (all four habits and the guard on one answer), how many answers share their opening words, and the check that no
  test prompt is in the training or router-fit data. Put the counts in a tracked file, then quote them.

## T-006 Rules that cost soundness: gate them, then retrain those topics (open, 2026-12-02)

Found by the audit of the two new models. The experts learn the answers the base model writes when told a topic's
rules. For some topics those told answers pass the guard less often than the model's plain answers. Gemma 4 12B,
guard passes on the same 40 training prompts per topic, plain -> told (the gate,
`data_review/gemma12b/gate_rules1.json`): security 37 -> 34 of 40 (93 % -> 85 %), explanation 30 -> 25 (75 % ->
63 %), performance 31 -> 27 (78 % -> 68 %), professional_email 31 -> 31 (78 % -> 78 %).

- On the same training prompts the rules lowered the guard for security, explanation and performance, not for email
  when all 40 email prompts are counted together.
- Email is the topic with the clearest guard loss in the test (42 -> 34 of 43 final; 42 -> 35 before the tune). The
  cause is established: next paragraph.
- The trained emails drop the sign-off and the sender line.

**The cause is established** (2026-12-02 late, after publication; `docs/LOCKED_FIXES.md` F-12). The experts copy the
answers the base model writes when it is told a topic's rules. Rules that make those answers less sound give a model
that is less sound. Measured on files under the private `data_review/` folder, not in git:

- The base model told the rules on the same 286 test prompts, a diagnosis and not training data. Guard passes plain /
  told / trained: Qwen3-4B 206 / 225 / 227, Gemma 4 12B 252 / 238 / 241. The trained model does what the told base
  model does, in total and mostly topic by topic.
- Email on Gemma: 42 plain, 34 told, 34 trained of 43. The whole loss is already in the told answers.
- Why the gate missed it: its 40 email prompts are of two kinds. Real-user requests went 11 -> 13 of 19 (the rules
  help). Template requests went 20 -> 18 of 21 (the rules hurt). Mixed: 78 % -> 78 %, so the topic passed. All 43
  test email prompts are of the template kind.
- Judge noise: the same Gemma answers judged a second time gave base 252 then 252 and trained 241 then 246. 14 and
  13 of 286 guard verdicts flipped (about 5 %). In both rounds the trained model is below base on email (42 -> 34,
  then 42 -> 36) and performance (30 -> 24, then 31 -> 26).
- Keeping only told answers that pass the guard cannot remove the cost: that picks the prompts where the style
  happened to fit, and the model learns the style and uses it on every prompt.
- F-12 has the per-topic numbers.

Corrected 2026-12-02: the plain / told / trained percentages first written here mixed the base model's plain answers
on the test prompts with told answers on training prompts, two different sets. They are removed.

Built: `python -m mosv.gate` (plain against told on training prompts; a topic passes when the habits rise by 0.10 and
the guard falls by 0.05 at most). It was not run before the current models were trained.

**The gate is now enforced** (commit `ad63983`, F-12):

- `python -m mosv.make_answers --check` runs the gate first (40 prompts per topic; `--gate-prompts N`). A topic whose
  rules fail gets no training answers. `--no-gate` skips it.
- A prompt may carry a `"group"` (its source or form). A topic also fails when one group loses the guard: a fall of
  more than 0.05 and on at least 2 answers.
- `python -m mosv.compare --check` prints `GUARD FELL on <topic>` when the model passes the guard on clearly fewer
  answers than the base model.
- Proof on the saved gate answers, email prompts grouped as `template` and `real-user`: Gemma 4 12B email now fails
  (real-user 0.579 -> 0.684 of 19; template 0.952 -> 0.857 of 21). Qwen3-4B email still passes (real-user 0.632 ->
  0.632; template 1.0 -> 0.952), which matches its test (41 -> 40). 70 tests pass.
- This does not change the published models and does not write better rules.

Measured so far, Qwen3-4B, 40 training prompts per topic, current rules (`data_review/qwen4b/gate_rules1.json`):
pass: debugging, performance, professional_email (guard 0.83 -> 0.80), security, teaching; fail: explanation (guard
0.65 -> 0.48), story (0.93 -> 0.78; the trained model's story guard did not fall on the test, so 40 prompts are few).

Gemma 4 12B, same 40 prompts per topic, current rules (`data_review/gemma12b/gate_rules1.json`), habits and guard,
plain -> told: pass: debugging (0.25 -> 0.62, 1.00 -> 1.00), professional_email (0.59 -> 0.69, a gain of exactly
0.10; 0.78 -> 0.78), story (0.64 -> 0.79, 0.95 -> 0.93), teaching (0.62 -> 0.99, 0.85 -> 0.88); fail, all three on
the guard: explanation (0.31 -> 0.70, 0.75 -> 0.63), performance (0.54 -> 0.91, 0.78 -> 0.68), security (0.48 ->
0.99, 0.93 -> 0.85). The first version of this result failed professional_email too: a rounding bug in the gate
computed its habit gain of exactly 0.10 as 0.0999 (`docs/LOCKED_FIXES.md` F-11, fixed).

The gate, run afterwards without groups, flags three of Gemma's topics and does not flag the one with the largest
guard loss. In the final test the four topics that pass went from 156 to 153 guard passes of 169, and the three that
fail from 96 to 88 of 117. But professional_email passes that gate and lost most in the test (42 -> 34 of 43). With
the email prompts gated by kind it fails (above). The earlier claim here, that the gate orders Gemma's topics the way the test
did, rested on the rounding bug and is withdrawn.

Second versions of three rule sets were written and tried on Qwen3-4B (not in the code; the code holds the rules the
released models were trained with):

- professional_email: "write a complete email: subject, greeting to the named recipient, body, sign-off with the
  sender's name and role; cover each key point with its content, naming it is not covering it; keep the asked tone".
  Gate: guard 0.80 -> 0.88, habits 0.69 -> 0.73. Retrained Qwen (run `all7e`): greeting 34 -> 43, sign-off 28 -> 43,
  sender name 28 -> 43 of 43 test emails; guard unchanged (40 of 43); but "every fact is given or a placeholder" fell
  from 0.84 to 0.26: the fuller emails invent details. Next: make that check part of the keep rule for this topic, or
  say "write [placeholder] for every detail the request does not give" more strongly, and gate again.
- security: told alone (without the general system-design rules), "first answer the question that was asked; compare
  options only when a choice is asked for; rollout only for a change to a running system; state as fact only what
  you are sure of". Qwen gate: guard 0.78 -> 0.75, habits 0.84 -> 0.70 (the checks were written for the first
  rules). Not yet gated on Gemma, where the first rules cost the most.
- explanation: "keep every step the answer needs, even in three paragraphs; never shorten a step into something
  false; one comparison only when it works like the real thing". Qwen gate: guard 0.48 -> 0.55 (plain 0.65), habits
  0.73 -> 0.51. Still fails: this topic may not be trainable as a short-answer habit on these models.

Done: why Gemma's email guard fell is found (above), and the gate that catches it is the default of
`mosv.make_answers --check`.

Still open:

- Rewrite the rules of the failing topics. Gemma 4 12B: explanation, performance, security, and email on template
  prompts. Qwen3-4B: explanation, story.
- Gate them with groups, on both models.
- Decide per model which topics are trained (a topic that fails is left to "none"); write the answers again for the
  changed topics, retrain, test.
- The performance gap on Gemma is not explained: 31 told and 24 trained of 40 on the test prompts. The trained model
  is below its teacher there, with weaker habits (0.91 told, 0.71 trained).
- One judge and 40 prompts make the gate noisy at its edge: use 60-80 prompts, or a second judging round, before
  dropping a topic.

## T-007 Story router and Qwen3 norm-bounded experts (done, 2026-12-06)

Resolution (commits `6366c7a`, `03b4011`, `fb57abe`):
- Fixed prompt-vs-answer class-weight skew in `mosv/router.py` (`F-14`, `6366c7a`), added in-RAM `MemStore` (`--router-in-ram`), stratified per-class sampling (`--router-per-class`), duplicate-slot merging (`collapse_state`), and sequential expert-aware fitting (`fit_sequential_in_ram`: fits L9 -> L18 -> L27 in RAM with active experts).
- Fixed Qwen3 cubic SwiGLU norm growth on multi-thousand-step runs (`F-13`, `03b4011`) via scale-invariant per-expert max-norm projection (`Steer.clamp_norms_` in `mosv/experts_qwen3.py`, called after `opt.step()` in `mosv/train.py` with `--weight-decay 0.01`).
- Trained all experts jointly on 44,718 newline-intact pairs (`story-full-20261206`, `val_ce: 2.7756 -> 1.6820`), unified duplicate `general_story + story -> story` (8 classes), fitted the sequential in-RAM router (`87.9 %` three-layer agreement-and-right, `99.5 %` `none` answer accuracy, `0` weak spots), and verified the norm-bounded GGUF against plain Qwen3-4B on all 27 uncapped diagnostic prompts: **27 / 27 natural stops, 0 loops, 0 chat preambles** (vs 5 / 27 loops in Round 1 and 2 / 27 loops before `clamp_norms_`).
- Docs updated: `docs/LOCKED_FIXES.md` (`F-13`, `F-14`).

### Story model checklist

- [x] Score the saved standalone router on all 10,310 held-out rows and inspect 12 fresh prompts.
- [x] Train all eight expert slots and verify the untuned MoSV GGUF (`story-full-20261206`, 44,718 train / 5,040 held-out pairs).
- [x] Draft the topic rubrics and everyday control rubric in `../creative data/expert-rubric.json` and calibrate LM Studio (`v6`: 18/18 quality decisions).
- [x] Build reviewed LM Studio answers + answered `none` controls and restore 100 % newline-intact formatting across raw sources.
- [x] Unify `general_story + story -> story` (8 classes), filter Q&A forum chatter from `worldbuilding`, and fit L9 -> L18 -> L27 sequentially in RAM with experts active (`0` weak spots).
- [x] Bound Qwen3 expert Frobenius norms (`Steer.clamp_norms_`, `F-13`) and verify plain Qwen3-4B vs untuned vs 8-class bounded MoSV in `llama.cpp` Vulkan on the 27 uncapped diagnostic prompts (`27/27` stops, `0` loops, `0` preambles).

## T-008 Creative v4 4-category token-span router, Soft Top-2 confidence blending, and 2-GPU zero-spill GRPO (done, 2026-12-09)

- **Status:** CLOSED
- **Opened:** 2026-12-08
- **Area:** `mosv/router.py`, `mosv/router_creative.py`, `mosv/experts_qwen3.py`, `mosv/gguf_qwen3.py`, `mosv/grpo.py`, `mosv/reward_writing.py`, `mosv/eqbench_eval.py`
- **Problem:** (1) Prior creative RL runs silently projected the Nov 30 coding router onto `story` (`99.4 %+` `none`) or used noisy 5-way story-level genre classes (`39â€“57 %` accuracy) or imbalanced Gutenberg-heavy 3rd-person pools (`52.6 %` L18 EQ-Bench 3rd-person accuracy). (2) Hard Top-1 (`argmax`) routing snapped 100 % to a single expert on 50/50 ambiguous tokens and flipped across `Q8_0` vs `bf16` boundaries. (3) Running PyTorch ROCm + 2-GPU 35B judge in one process leaked `rocBLAS` workspace and spilled into Windows shared RAM.
- **Resolution** (commits `21cce2f`, `4503e11`):
  - Built 1:1 domain-symmetric (`600` human + `512` modern Qwen3-4B stories per POV) 4-category token-span router (`none`, `dialogue`, `first_person`, `third_person_narrative`) with unit-hypersphere normalization (`80.2â€“98.4 %` unseen L18/L27 accuracy; `99.80â€“99.99 %` live EQ-Bench creative gate, `F-15`).
  - Upgraded Qwen3 MoSV to calibrated **Soft Top-2 (`SOFTMAX`, `expert_used_count = 2`)** confidence blending + Phase A router logit jitter (`0.08`), sync-free batched static-shape SwiGLU hooks, fused `-F.cross_entropy` target logprobs, unmasked causal SDPA, `0.04s` byte-exact in-place GGUF patching (`gguf_qwen3.patch_inplace`), 6-slot `24/76` 2-GPU `Qwen3.6-35B-A3B` local judging, and isolated `--_gpu-worker` ROCm subprocess updates (`0.00 GiB` shared-RAM spill across all 12 waves, `F-16`).
  - Verified on 3-seed Ã— 3-pass EQ-Bench Creative Writing v3 (`576` total paired evaluations, `results/creative_v4_4cat_top2_qwen3_4b.json`): **`39.05` vs `36.52` Base (`+2.54`, 95 % CI `[+0.69, +4.33]`, statistically significant, `23W / 9L = 71.9 %`, `96/96` clean stops)** â€” winning on all 3 seeds (`+5.38`, `+0.72`, `+1.50`) and nearly doubling the 2-class Top-1 gain (`+1.37`). Shipped to `C:\llm\models\qwen3-4b-steer\qwen4b\MoSV-Qwen3-4B-Creative-v4-4Cat-Top2-Q8_0.gguf` (`sha256: aadd222d27090eaae54eef084886b35fbe9cc31dbec01142824ae47250739e8c`). `94` unit tests pass.
- **Docs to update:** `docs/V4_CREATIVE_PIPELINE.md`, `docs/V2_RL_STRATEGY.md`, `docs/V2_NOTES.md`, `docs/LOCKED_FIXES.md` (`F-15`, `F-16`), `docs/README.md`, `results/README.md`, `results/creative_v4_4cat_top2_qwen3_4b.json`.

## T-009 Retire Qwen3.6-35B-A3B for Qwen4-35B-A3B (LM Studio ROCm custom flags) and build v5 novel-by-novel chapter curriculum (open, 2026-12-09)

- **Status:** IN PROGRESS
- **Opened:** 2026-12-09
- **Area:** `mosv/reward_writing.py`, `mosv/eqbench_eval.py`, `mosv/grpo.py`, `tests/test_audit_fixes.py`
- **Goal:**
  1. Retire `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` everywhere and replace it with `Qwen4-35B-A3B` (`C:\Users\mhnda\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) running on LM Studio's ROCm `2.86.1` `llama-server.exe` (or via `lms.exe` on `port 1234`) with the user's exact saved custom settings (`--no-webui --jinja --lazy-mode off --ctx-size 338699 --main-gpu 0 --split-mode layer --ctx-checkpoints 32 --batch-size 2048 --ubatch-size 512 --threads 10 --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on --kv-offload --kv-unified --load-mode none --override-tensor per_layer_token_embd.weight=CPU --n-cpu-moe 0 --n-gpu-layers 999`, no `--mmproj`, no `--tensor-split`, `enable_thinking: false`).
  2. Implement the `v5` Novel-by-Novel Chapter Curriculum (`Ch 1 Genesis`, `Ch 2â€“3 Bridges`, `Mid Engine`, `Final 2 Chapters`, 6 task granularities) and Position-Aware 1â€“5 Reader Rubric + 3-Zone Anti-Slump GRPO once the user approves the updated `v5` plan.

## T-010 Zero-offload 26K-token 2-Replica MoSV unified Story Expert SFT + 2-class router (done, 2026-12-11)

- **Status:** CLOSED
- **Opened:** 2026-12-10
- **Area:** `mosv/sft_experts.py`, `mosv/experts_qwen3.py`, `mosv/router_story_2cat.py`, `mosv/eval_novel_v5.py`, `tests/test_sft_experts.py`, `docs/SFT_EXPERTS_2REPLICA.md`, `docs/LOCKED_FIXES.md` (`F-17`, `F-18`)
- **Resolution** (commits `6a5c584`, `7fd71e4`):
  - Built pure-VRAM `26,624`-token 2-Replica SFT trainer (`mosv/sft_experts.py`) with immediate 128-token chunked CE backward (`74 MiB` peak), C++ `F.rms_norm` + `enable_gqa=True` SDPA + `_TiledFrozenMLP`, disk-backed `DiskTokenDataset` + 2-batch `BatchPrefetcher` (`1.96 + 1.97 GiB` worker RAM), proactive `empty_cache()` + `13.6 / 13.2 GiB` WDDM allocator caps (`F-17`), LPT cost balancing, and `SharedMemory` symmetric `AdamW` (`replica_max_diff = 0.0e+00`).
  - Trained Round-1 `ff=512` (`11.80M`-param) unified Story Expert across all `6,172` intact examples (`386/386` steps, held-out `eval_loss`: `3.1015 -> 2.6867`, `ppl 22.23 -> 14.68`), fitted sequential in-RAM 2-class (`none` vs `story`) router (`98.9â€“99.6 %` unseen accuracy, `100 %` `none` on hard-negative Jira/code/non-fiction), and exported `MoSV-Story-Writer-SFT-v2-Q8_0.gguf`.
  - Locked `Vulkan + q8_0` KV + standard Qwen3 non-thinking story sampling (`F-18`) in `mosv/eval_novel_v5.py`, beating Base `5W / 3L` (`+2.48` vs `+0.72` Net Reference Reward) with `-96 %` AI-prose habits (`0.07` vs `1.66`), Voice `4.38` vs `2.94` (`+1.44`), and Continuity `3.75` vs `2.62` (`+1.13`) (`results/samples/sft_v2_vs_base_comparison.json`). `108` unit tests pass.
- **Docs to update:** `docs/SFT_EXPERTS_2REPLICA.md`, `docs/LOCKED_FIXES.md` (`F-17`, `F-18`), `docs/README.md`, `CHANGES.md`.

## T-011 Round-2 continual 2-Replica Story Expert SFT on 13,976 curated real-novel examples (done, 2026-12-11, `1a763ed`)

- **Status:** CLOSED
- **Opened:** 2026-12-11
- **Area:** `mosv/curate_novels_round2.py`, `mosv/sft_experts.py`, `mosv/router_story_2cat.py`, `mosv/eval_novel_v5.py`, `results/samples/sft_v3_vs_v2_vs_base_comparison.json`
- **Resolution:**
  - Completed `874 / 874` steps (`465.6m`, `0` WDDM stalls, `replica_max_diff = 0.0e+00`, `2.71 + 2.76 GiB` RAM) across `13,976` intact pure-fiction rows (`33.20M` target tokens, `max_seq = 26,288 <= 26,624`), lowering 48-book unseen `eval_loss` from `2.6032 -> 2.5947` (`ppl 13.39`).
  - Fitted sequential in-RAM 2-class (`none` vs `story`) router with Round-2 `steer_sft_best.pt` active (`98.96â€“99.04 %` `none` and `99.50â€“99.62 %` `story` L18/L27 unseen answer accuracy, `98.41 %` 3-layer agreement, `100.0 %` `none` on hard-negative Jira/code/non-fiction), exported `MoSV-Story-Writer-SFT-v3-Q8_0.gguf`, and installed it into LM Studio.
  - Verified in blind 3-way `Vulkan + q8_0 + DRY=0.8` evaluation (`results/samples/sft_v3_vs_v2_vs_base_comparison.json`): **`5W / 3L` vs Base (`+1.45` vs `+1.16` Net Reward) AND `5W / 3L` vs Round-1 `SFT-v2` (`+1.45` vs `+1.31`)**, `0 / 8` loops, `-93 %` AI-prose habits (`0.10` vs `1.41` Base, `-55 %` vs Round 1's `0.22`), lifting Voice (`3.12 -> 3.62 -> 3.81`), Continuity (`2.81 -> 2.88 -> 3.25`), and every rubric dimension over Round 1. `108` unit tests pass.
- **Docs to update:** `docs/SFT_EXPERTS_2REPLICA.md`, `docs/LOCKED_FIXES.md` (`F-18`), `docs/README.md`, `CHANGES.md`.
