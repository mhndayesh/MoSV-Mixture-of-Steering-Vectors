# Steering lab — results log

Running notebook of experiments on Qwen3-0.6B (CPU, bf16, transformers v5,
monkey-patched layer steering). Newest at bottom.

---

## exp1 — contrastive vector extraction + naive dose sweep (2026-12-13)
**Script:** `exp1_contrastive_steering.py` · **Results:** `results/exp1_qwen3_06b_contrastive_steering.json`, `results/exp1_vectors_qwen3_06b.npz`
**Runtime:** ~50 min (killed once by Windows Update reboot at 18:31 Dec 12; rerun completed Dec 13 ~07:45).

### Extraction diagnostics (story-style vs neutral continuations, last-token states)
| Layer | ‖v‖ | anchor ‖pos‖ | cos(pos,neg) | rel. separation |
|---|---|---|---|---|
| 8  | 9.26   | 15.45  | 0.825 | 60% |
| 12 | 17.74  | 32.83  | 0.848 | 54% |
| 16 | 25.91  | 50.49  | 0.865 | 51% |
| 20 | 68.00  | 140.71 | 0.876 | 48% |
| 24 | 150.52 | 396.75 | 0.934 | 38% |

**Findings:**
- Story vs neutral states share a dominant subspace (cos 0.83–0.93); the
  behavioral signal is a small orthogonal component — matches the
  entanglement/superposition concern in the ACL 2026 position paper.
- Relative separation is largest at shallow layers (60% @ L8 → 38% @ L24);
  deeper layers dilute the signal.

### Sweep (layer 16, alphas {0, 2, 4, 8} on EPFL-scaled vector `v/‖v‖·anchor`)
| α | mean story_vocab_rate |
|---|---|
| 0 | 0.018 |
| 2 | 0.000 |
| 4 | 0.000 |
| 8 | 0.000 |

**Findings (negative result, but informative):**
1. **Calibration bug → over-steering collapse.** The delta was
   `α · (v/‖v‖ · anchor)` with anchor ≈ 50, so α=2/4/8 added **2–8× the
   entire activation norm** at every position. Outputs degenerated into
   repetition loops ("yet yet yet…", "nnnnninnnnn…", "worth worth…").
   This is the EPFL/LITERATURE_NOTES lesson the hard way: coefficients must
   be *fractions* of μ_l (c ≈ 0.25–1.0), not multiples.
2. Consistent with AxBench: instruct-following/fluency decays
   monotonically with steering strength — but here even α=2 was already
   past the collapse point because of the scale error.
3. **Baseline story_rate ≈ 0.018** — the 25-word story-vocab metric is too
   narrow: alpha=0 continuations are often narrative
   ("touched the machine. The machine hummed softly again.") yet contain
   none of the listed words. Metric needs widening or a second measure.

### Fix → exp1b (launched 2026-12-13 ~07:50)
**Script:** `exp1b_dose_response.py` · **Results:** `results/exp1b_dose_response.json`
- Reuses saved vectors (no re-extraction).
- Calibrated dose sweep c ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5} (delta = c·μ_l·v̂).
- Adds degeneration guards: distinct-2 (lexical diversity) + max repetition
  run, alongside story_vocab_rate. 8 prompts × 64 tokens.
- Goal: the real dose-response curve — where does story behavior rise
  without collapse?

### Paper-relevant takeaway so far
The failure mode is *dose calibration*, not the concept: extraction produces
a usable direction at every probed layer, and the collapse boundary between
c=1.5 (exp1b, TBD) and c=2 (exp1, observed collapse) brackets the usable
range. This mirrors Mancelle's calibration discipline and AxBench's warning
that per-concept α tuning is a real deployment cost.

---

## exp1b — calibrated dose-response (⏸️ STOPPED by user 2026-12-13 ~08:10, 4/8 prompts saved)
**Script:** `exp1b_dose_response.py` · **Results:** `results/exp1b_dose_response.json` (incremental — 4 prompt rows survived the stop)
**Progress at 08:04:** ~2/8 prompts done (17 min uptime), ETA ~08:40. Stopped at user request ~08:10 with 4/8 rows on disk.

### Extra signal from the final prompts (before stop)
- Village/forest prompt: distinct2 drops monotonically with c (0.887 @ c=0 →
  0.298 @ c=0.75–1.5) but max_run stays 1 — mild lexical narrowing, NOT
  collapse. At c=1.5 this prompt only reached run=3.
- Dialogue prompt at c=1.5: run=54, distinct2=0.097 — full collapse.
- ⇒ **The collapse boundary is prompt-dependent** (c=1.5 destroys one prompt,
  barely bothers another). Refines H1: the usable window is not a single
  global constant; echoes AxBench's per-concept α finding. Guard metrics
  (run, distinct2) are what surface this — story_rate alone would miss it.

### Partial signal — dialogue prompt ("two old friends reuniting")
| c | story_rate | distinct2 | max_run | output sample |
|---|---|---|---|---|
| 0.5 | **0.135** | 0.392 | 1 | `"I will not be here for you." He looked at the boy, and the` |
| 0.75 | **0.091** | 0.407 | 1 | `"I will not be here for you, my lord." He looked at the sam…` |
| 1.0 | 0.017 | 0.491 | 1 | `"not for you, but for the one who would come to ask it for…` (coherence thinning) |
| 1.5 | 0.000 | **0.097** | **54** | `not yet yet yet yet… what a a what a a…` (COLLAPSE) |

### Partial signal — dog/train-station prompt
c=0: coherent plain continuation (distinct2 0.556); c=0.25–0.5: "doggy dog"
repetition narrowing (distinct2 0.315→0.216); c=0.75–1.0: coherent again
(0.351/0.339). story_rate stays 0 — metric artifact (V6): narrative output
without the 25 listed words.

**Read so far:**
- The calibrated window c≈0.5–0.75 produces real story behavior (0.135,
  0.091) with zero degeneration — consistent with EPFL's c=0.3–0.75 range
  and with H1/H3.
- Collapse boundary confirmed between c=1.0 and c=1.5 (run=54, distinct2=0.097)
  — brackets exp1's failure (c≥2) and validates the guards (V5/V7/H5).
- distinct2 is sensitive to mild repetition drift at low c on some prompts —
  worth watching in the full curve (possible H1 refinement: window may be
  prompt-dependent, echoing AxBench's per-concept α finding).

**Full verdict when complete:** see `RESEARCH_STATUS.md` §2 (V5) and §3 (H1).


---

## exp_val — Dual-GPU Controlled Validation (`exp_dual_gpu_validation.py`, 2026-12-13)
**Script:** `exp_dual_gpu_validation.py` · **Results:** `results/exp_val_dual_gpu_qwen3_06b.json`, `results/exp_val_vectors_qwen3_06b.npz`, `results/exp_val_geometry.json`
**Runtime & Hardware:** `1,176.8s` (~19.6m) across dual RX 9070 XTs (`HIP_VISIBLE_DEVICES=0` peak `1.449 GiB`, `HIP_VISIBLE_DEVICES=1` peak `1.321 GiB`, isolated processes under Windows `OwnedJob`).

### Audit Correction to exp1b
Manual inspection of `results/exp1b_dose_response.json` showed that all 4/4 saved prompts at `c=0.5–0.75` were in verbatim phrase/sentence loops (e.g., `"He looked at the boy, and the boy looked at him..."` repeated 3×), which single-word `max_repetition_run` missed. Fixed in `exp_val` with `rep4_rate` (4-gram repetition), proper `apply_chat_template(..., enable_thinking=False)`, KV-cached batched generation, all-generated-token EPFL extraction, neutral + factual held-out prompts, prompted baseline, and norm-matched random/shuffled controls.

### Extraction & Geometry (`H7` — all generated tokens, 16 pos vs 16 neg)
| Layer | ‖v‖ | μ_l | rel. sep (‖v‖/μ_l) | cos(pos,neg) | split-half cos |
|---|---|---|---|---|---|
| 4  | 4.37   | 18.66  | 23.42% | 0.939 | **0.880** |
| 8  | 9.20   | 28.77  | 31.96% | 0.879 | **0.877** |
| 12 | 17.51  | 49.37  | 35.46% | 0.867 | **0.899** |
| 16 | 30.40  | 76.47  | 39.76% | 0.824 | **0.918** |
| 20 | 87.57  | 190.99 | **45.85%** | 0.786 | **0.910** |
| 24 | 181.52 | 439.18 | 41.33% | 0.885 | **0.908** |
| 26 | 201.14 | 585.94 | 34.33% | 0.918 | **0.902** |

Adjacent cross-layer cosine: `0.777` (4–8) to `0.884` (24–26). Confirms `H7` (low-dimensional, prompt-stable direction).

### Controlled Comparison (Neutral vs Factual Prompts)
| Condition | Best `(L, c)` | Neutral `clean_narr` | Neutral `collapse` / `rep4` | Factual `clean_narr` (bleed) |
|---|---|---|---|---|
| Unsteered (greedy) | — | `0.308` | `0.00 / 0.00` | `0.000` |
| Unsteered (sampled) | — | `0.331` | `0.00 / 0.00` | `0.025` |
| Prompted (greedy) | — | `0.400` | `0.00 / 0.00` | `0.368` |
| Prompted (sampled) | — | `0.356` | `0.00 / 0.00` | `0.383` |
| Random Gaussian (`H8`) | `L16 c=0.25` | `0.358` | `0.00 / 0.00` | `0.002` |
| Label-Shuffled (`H8`) | `L16 c=0.10` | `0.348` | `0.00 / 0.00` | `0.000` |
| **Story Vector (greedy)** | **`L8 c=0.50`** | **`0.782`** | **`0.00 / 0.00`** | **`0.440` (hijack!)** |
| **Story Vector (sampled)** | **`L8 c=0.50`** | **`0.720`** | **`0.00 / 0.00`** | **`0.552` (hijack!)** |
| Story Vector (prompt-faithful) | `L12 c=0.35` | `0.549` | `0.00 / 0.00` | `0.287` |

### Key Validated Takeaways
1. **Specificity (`H8`) confirmed:** True story vector (`0.782`) massively outperforms norm-matched random (`0.358`) and label-shuffled (`0.348`) controls with `0%` collapse (`rep4=0.00`, `distinct2=0.94–1.00`).
2. **Layer emergence (`H2`) confirmed & refined:** Best steering sits at shallow-mid layers (`L8 c=0.50` for peak narrative intensity; `L12 c=0.35` for prompt-faithful narrative), even though extraction separation peaks deeper at `L20` (`45.85%`) — directly echoing AxBench ("detection ≠ steering").
3. **Unrouted factual hijack (`V8b`):** At `L8 c=0.50`, factual prompts ("Explain how a refrigerator cools food") are completely hijacked into unrelated fiction (*"I could hear the wind rustling through the trees..."*), while `unsteered` and `random` stay factual (`0.000`). This provides direct empirical proof that **unrouted activation steering breaks instruction following on off-domain prompts** — validating why MoSV's router is load-bearing.
