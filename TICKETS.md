# Tickets

Open work that spans sessions. A closed ticket is deleted from this file; the commit history keeps it.

## T-001 New paper, from scratch, with new charts (open, 2026-12-02)

Write `paper/mosv.md` again from scratch for the current method (router first, direct supervised training, packed 4-bit
training, the router data pipeline) once MoSV-Gemma-4-12B is trained.

- Results of both models side by side: MoSV-Qwen3-4B-Coder and MoSV-Gemma-4-12B (router accuracy per class, habits per
  check, guard, answer length, cut-off answers, training time and memory).
- New charts made from the result files, for both models. No chart from the RL era: those papers and figures are in
  `paper/archive/`.
- Every number cited to its file; limits stated plainly.

Waits for: Gemma router (`router_g6`), Gemma training answers, expert training, the comparison on the 114 test prompts.

## T-002 Tune the routers with the experts on (open, 2026-12-02)

All three routers are fitted on the plain model's hidden states. When the model runs, the expert at layer 12 has
already nudged what reaches layers 24 and 36, so those two routers decide on data they never saw.

- After the experts train: collect hidden states with the experts on and refit the routers (same labels, same data).
- Report each layer's accuracy with experts off vs on, and how often the three layers pick the same expert per token.
- If the routers change a lot, run one short expert round with the new routers.
- Train the routers live from a hook while the model runs (no disk cache) where it is faster.

## T-003 New training method: routers and experts in one run (open, 2026-12-02)

Train both together so the routers always see the current experts: each step mixes a router batch (labeled texts,
label loss on the hidden states) and an expert batch (answers, cross-entropy). Ends the round-by-round order of T-002
and becomes the repo's default if it matches or beats it. Needs: mixed batches (78k router texts vs ~1k answers), a
test that it equals the two-step result on a small run.

## T-004 Docs: record the training order and the between-layers point (open, 2026-12-02)

Do after T-002 is finished and measured, before the Gemma release is pushed. Docs read on 2026-12-02: every one
describes two steps (router, then experts) and none says the routers are tuned with the experts on.

The method to record, in the same words everywhere:

1. Router on the plain model (labeled texts, no experts).
2. All experts in one run, with that router picking.
3. Router-only tuning run with the experts on and frozen (T-002). Report accuracy with experts off vs on.

Facts that are written nowhere yet:

- Each token is routed again at each of the three layers, so the expert can change between layers of one pass.
  Routers at the 2nd and 3rd layer read data the earlier experts already changed; fitted on the plain model alone
  they decide on data they never saw. Step 3 is the fix.
- A router cannot be trained from the answer loss: the pick is a hard top-1 (no learning signal) and without labels it
  drifts to one or two experts.
- Gemma has one output strength (`w2`) per layer, shared by all experts (llama.cpp `gemma4` stores one). So Gemma's
  experts train in one run; separate runs would each learn their own strength. Qwen has none.
- Experts can be trained without a router by routing each answer by its label (not built; option kept for T-003).

Where each doc is short:

| File | Now | Needs |
|---|---|---|
| `README.md` (method table, line 160 "router first, then all experts in one run") | two steps | step 3, the between-layers point in the Router row |
| `docs/QUICKSTART.md` section 7 ("Step 1 fits the router, step 2 the experts") | two steps | step 3 and its command; what to read in the log |
| `docs/ROUTER_PIPELINE.md` run list (steps 0-7) | ends at the experts | step 8 the tune; result table: experts off vs on |
| `docs/MAINTAINER.md` | taken off `main` on 2026-12-02 (last at commit `cdc134a`) | nothing, unless it is written again: then the three-step order, the Gemma run names |
| `docs/history/REFERENCE.md` line 292 ("Router: fitted once before training") | out of date after T-002 | the three-step order |
| `docs/history/TRAINING_BIBLE.md` | no rule on router order | one rule: tune the router with the experts on, and why |
| `docs/history/V6_GEMMA.md` line 303 ("not refitted afterwards") | true for v6.0.1 | leave (history); add a pointer to the current order |
| `paper/mosv.md` 4.4, 4.5, 8 Limits | two steps; the gap is not in Limits | goes into the rewrite (T-001): step 3, the measured off/on numbers |
| `release/MoSV-Qwen3-4B-Coder/README.md` | "Router first" | a limit line: its routers were not tuned with the experts on |
| New `release/MoSV-Gemma-4-12B` card | not written | the three-step order and its numbers |
| `mosv/train.py` docstring (lines 21-22), `mosv/router.py` `collect` docstring | two steps, "base model's hidden states" | step 3 once the code exists |

## T-005 Results and claims come from the current models only (open, 2026-12-02)

The headline numbers in the README, the docs and the new paper were measured on older models (v6.0.1 Gemma and Qwen,
trained the old way). Plan: train both base models with the current method, then state the claims on those.

- Gemma 4 12B: in progress (router, experts, router tune with experts on: T-002).
- Qwen3-4B: train again with the current pipeline (performance rules v2, quality-scored prompts, the same three
  steps), so both models are the same version of the method.
- Same test design for both: unseen prompts, base answers written the same way, strict counts
  (better / worse / same), cut-off answers reported, one result file per model tracked in `results/`.
- README, docs and the paper (T-001) quote only those results. Older models stay as history, with their numbers
  corrected where they were wrong ("better on X %" counted a tie as half a win) and clearly marked as older.

## T-006 Rules that cost soundness: gate them, then retrain those topics (open, 2026-12-02)

Found by the audit of the two new models. The experts learn the answers the base model writes when told a topic's
rules. For some topics those told answers pass the guard less often than the model's plain answers, and the trained
model then shows the same loss. Gemma 4 12B, guard passes of plain / told / trained: security 100 % / 80 % / 71 %,
explanation 74 % / 63 % / 58 %, professional_email 98 % / 78 % / 81 %.

Built: `python -m mosv.gate` (plain against told on training prompts; a topic passes when the habits rise by 0.10 and
the guard falls by 0.05 at most). It was not run before the current models were trained.

Measured so far, Qwen3-4B, 40 training prompts per topic, current rules (`data_review/qwen4b/gate_rules1.json`):
pass: debugging, performance, professional_email (guard 0.83 -> 0.80), security, teaching; fail: explanation (guard
0.65 -> 0.48), story (0.93 -> 0.78; the trained model's story guard did not fall on the test, so 40 prompts are few).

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

To do: run the gate on Gemma 4 12B with the current rules (all seven topics); settle the three rule sets with the
gate on both models; decide per model which topics are trained (a topic that fails is left to "none"); write the
answers again for the changed topics, retrain, test. One judge and 40 prompts make the gate noisy at its edge: use
60-80 prompts, or a second judging round, before dropping a topic.
