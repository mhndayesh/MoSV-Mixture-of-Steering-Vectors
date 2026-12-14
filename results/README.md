# Results (Latest Verified Milestone)

Measured benchmark numbers behind the current production artifact (`MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf`), [`README.md`](../README.md), and [`paper/mosv.md`](../paper/mosv.md).

| File | Model | What it holds |
|---|---|---|
| [`sft_v5_envelope_sweep.json`](sft_v5_envelope_sweep.json) | `MoSV-Story-Writer-SFT-v5-Env8` (`Qwen3-4B-Instruct-2507`, `6×256` on `[14,17,21,29,32,34]`) | Exact `0% → 10%` flat runtime `\|\|Expert\|\| / \|\|Base MLP\|\|` sweep on 3 prompts / 7 turns (`0–100` objective rubric): peaks at **`8.0%` flat (`78.2` vs `53.8` Base, `9 → 2` slop, `2/7 → 5/7` dialogue, `c4=0.016, r4=0.005`)** |
| [`sft_v6_envelope_sweep.json`](sft_v6_envelope_sweep.json) | `SFT-v6` Full-Novel Multi-Turn (`Qwen3-4B-Instruct-2507`, 58 train / 4 eval complete novels up to `72k` tokens) | Exact `1% → 10%` flat runtime envelope sweep on the same 3-prompt / 7-turn rubric: peaks at **`8.0%` flat (`74.3`, `3` slop, `6/7` dialogue)** |

Earlier historical results (`v4`, `v5`, `v6.0.1`, 7-topic Dec-02 runs, `v4` 4-cat GRPO, `SFT-v2/v3` samples) are preserved in [`../archive/results_legacy/`](../archive/results_legacy/).
