# Tickets

Open work that spans sessions. Closed ones move to CHANGES.md.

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
