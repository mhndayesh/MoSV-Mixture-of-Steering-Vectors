# Results (Latest Verified Milestone)

Measured benchmark numbers behind the current production artifact (`MoSV-Story-Writer-SFT-v5-Env8-Q8_0.gguf`), [`README.md`](../README.md), and [`paper/mosv.md`](../paper/mosv.md).

| File | Model | What it holds |
|---|---|---|
| [`sft_v5_envelope_sweep.json`](sft_v5_envelope_sweep.json) | `MoSV-Story-Writer-SFT-v5-Env8` (`Qwen3-4B-Instruct-2507`, `6×256` on `[14,17,21,29,32,34]`) | Exact `0% → 10%` flat runtime `\|\|Expert\|\| / \|\|Base MLP\|\|` sweep on 3 prompts / 7 turns (`0–100` objective rubric): peaks at **`8.0%` flat (`78.2` vs `53.8` Base, `9 → 2` slop, `2/7 → 5/7` dialogue, `c4=0.016, r4=0.005`)** |
| [`sft_v6_envelope_sweep.json`](sft_v6_envelope_sweep.json) | `SFT-v6` Full-Novel Multi-Turn (`Qwen3-4B-Instruct-2507`, 58 train / 4 eval complete novels up to `72k` tokens) | Exact `1% → 10%` flat runtime envelope sweep on the same 3-prompt / 7-turn rubric: peaks at **`8.0%` flat (`74.3`, `3` slop, `6/7` dialogue)** |
| [`qwen4_35b_settled.json`](qwen4_35b_settled.json) | `Qwen4-35B-A3B-NVFP4` (`self_settle`) | 40-layer discovery & router audit settling on `K=6` GDN layers **`[14, 18, 22, 26, 32, 37]`** (`ff=256`, `9.44M` params) |
| [`qwen4_35b_env8_sweep.json`](qwen4_35b_env8_sweep.json) | `Qwen4-35B-A3B` MoSV v1 (`150` steps, `9.83M` tok) | Calibrated `8.0%` flat sweep (`ppl 10.75 → 9.48` on 12 unseen books; `2.3639 → 2.2127` on 24 books) & 2-class router (`99.1%–99.97%` story) |
| [`qwen4_35b_v2_env8_sweep.json`](qwen4_35b_v2_env8_sweep.json) | `Qwen4-35B-A3B` MoSV v2 `allclean` (`250` steps, `16.38M` tok, F-19) | Exact `8.0%` flat calibration (`7.86%–8.10%` mean across `L14–L37`), Step-250 `eval16 = 2.2633` (`ppl 9.61` vs Base `11.17`, `-1.56 PPL`), 2-class router (`99.09%–100%` story, `98.07%–100%` hard-neg) |

Earlier historical results (`v4`, `v5`, `v6.0.1`, 7-topic Dec-02 runs, `v4` 4-cat GRPO, `SFT-v2/v3` samples) are preserved in [`../archive/results_legacy/`](../archive/results_legacy/).
