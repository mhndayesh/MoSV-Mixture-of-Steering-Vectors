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

Waits for: Gemma router (`router_g5`), Gemma training answers, expert training, the comparison on the 114 test prompts.
