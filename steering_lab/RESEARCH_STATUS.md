# Steering Research — Master Status, Verdicts & Hypotheses Ledger

**Program:** small-model behavior steering on dual RX 9070 XT GPUs (ROCm, Qwen3-0.6B first), feeding the
MoSV (Mixture-of-Steering-Vectors) enhancement roadmap and a rigorous paper draft.
**Updated:** 2026-12-13 08:35 AST · **Owner:** Antigravity (takeover) · **Status:** Phase 1 validated on dual GPUs

---

## 0. Hard constraints (from user)

| # | Constraint | Source |
|---|---|---|
| C1 | **Dual-GPU ROCm enabled (lifted Dec 13 ~08:10)** — use two isolated single-GPU processes (`HIP_VISIBLE_DEVICES=0/1`, WDDM VRAM caps `<=13.6/13.2 GiB`, Windows `OwnedJob`), zero P2P, zero RAM offload. | user, Dec 13 2026 |
| C2 | "Harvard-level research" mandate: full freedom to install/search, real measured numbers, rigor over claims. | user, Dec 2026 |
| C3 | Heavy training (S2/S3 at 0.4–1B) needs explicit user approval + idle-GPU timing or cloud spot; nothing paid. | standing |
| C4 | AxBench discipline: any fancy method must beat plain baselines (greedy, prompted, LoRA) before claiming a win. | literature |

---

## 1. Timeline

| When | Event |
|---|---|
| Dec 12 ~16:00 | Literature survey (3 search backends); `docs/STEERING_RESEARCH_2026-12.md` written in MoSV repo (Track A: E1–E7 repo enhancements; Track B: S1–S3 training designs). |
| Dec 12 ~17:00 | `steering_lab` created (uv venv, CPU torch + transformers + deepsteer). exp1 written. |
| Dec 12 ~17:20 | exp1 v1 **crashed**: transformers v5 `GradientCheckpointingLayer` + return-value forward hooks → `'tuple' object has no attribute 'dtype'`. Fixed via monkey-patched `layer.forward` + `gradient_checkpointing_disable()`. |
| Dec 12 17:27–17:42 | 2 research subagents deep-read 7 papers → exact recipes + evaluation-rigor checklist (distilled into `LITERATURE_NOTES.md`, research notes #1–2). |
| Dec 12 18:31 | **Windows Update forced reboot** — killed exp1 mid-run (event log: `MoUsoCoreWorker.exe`, "Operating System: Upgrade (Planned)"). Not a crash; not experiment-caused. |
| Dec 13 ~06:52 | Reboot diagnosed; exp1 hardened (vectors → `.npz` immediately; sweep results written incrementally) and relaunched. |
| Dec 13 ~07:45 | **exp1 complete.** Extraction good; sweep collapsed at α≥2 → diagnosed as dose-calibration error (delta = 2–8× anchor norm). |
| Dec 13 ~07:50 | exp1b written (calibrated dose sweep + degeneration guards) and launched. |
| Dec 13 ~08:04 | exp1b partial signal reported; stopped at 4/8 prompts. |
| Dec 13 ~08:11 | **Audit of exp1/exp1b/exp2:** Found 5 flaws — `exp1b` `c=0.5–0.75` was actually in verbatim sentence loops (missed by single-word `max_run`), raw completion without chat template caused baseline loops, `O(T^2)` no-KV-cache CPU loop, last-token-only extraction, and all-story test prompts. |
| Dec 13 ~08:33 | **Dual-GPU controlled validation (`exp_dual_gpu_validation.py`) complete in 19.6m** (VRAM `1.45 / 1.32 GiB`). Validated `H1`, `H2`, `H5`, `H7`, `H8` with 3 arms (`story`, `random`, `shuffled`), 7 layers × 8 doses, prompted baseline, `rep4_rate` loop guard, and factual-bleed check. |

---

## 2. Verdict ledger

Statuses: ✅ CONFIRMED · ❌ REFUTED · 🟡 PARTIAL · ⏳ PENDING

### From our own experiments

| ID | Claim | Verdict | Evidence |
|---|---|---|---|
| V1 | Contrastive extraction (story vs neutral continuations) yields a usable steering direction at every probed layer (8/12/16/20/24) | ✅ | exp1: ‖v‖ 9.3→150.5, anchors 15→397, saved in `exp1_vectors_qwen3_06b.npz` |
| V2 | Steering states of "story" vs "neutral" prompts share a dominant subspace; the behavioral signal is a small orthogonal component | ✅ | exp1: cos(pos,neg) = 0.825–0.934 across layers |
| V3 | Relative separation (‖v‖/μ_l) peaks at mid-deep layers (`L20: 45.85%`) under proper all-token chat-template extraction (NOT L8 as raw last-token exp1 suggested) | ✅ (corrected) | `exp_dual_gpu_validation`: L4 `23.4%` → L8 `32.0%` → L16 `39.8%` → **L20 `45.9%`** → L26 `34.3%` |
| V4 | Naive high-dose steering (delta ≥ 1.0–2.0× μ_l) collapses generation into repetition loops | ✅ | exp1 (α≥2) + dual-GPU sweep: `c=1.0` collapses 67–100% at L4/L8/L12/L16/L24/L26 |
| V5 | A calibrated dose window (`c ≈ 0.25–0.50` at L8–L12) genuinely lifts narrative prose with **0% collapse (`rep4=0.00`, `d2≥0.94`)** under proper chat-template + KV-cache decoding; original exp1b `c=0.5` was actually sentence-looping | ✅ (validated & corrected) | `exp_val_dual_gpu_qwen3_06b.json`: L8 `c=0.5` `clean_narr=0.782` (greedy) / `0.720` (sampled) vs unsteered `0.308`, prompted `0.400`, random `0.358`, shuffled `0.348` (`0%` collapse) |
| V6 | The 24-word story-vocab metric undercounts narrative output and rewards looping; composite `clean_narrative` + `rep4_rate` fixes both | ✅ | exp1 + dual-GPU audit |
| V7 | Single-word `max_run` misses phrase/sentence loops; adding 4-gram repetition (`rep4_rate >= 0.20`) + `distinct2 < 0.45` reliably flags all degeneration | ✅ (upgraded) | Caught 4/4 hidden loops in exp1b; clean `0.00` rep4 at L8 `c=0.5` / L12 `c=0.35` |
| V8 | Dual-GPU ROCm isolated-process sweeps cut 3-arm × 7-layer × 8-dose experiments to ~20 min at `~1.4 GiB` VRAM/card | ✅ (upgraded) | `exp_dual_gpu_validation.py`: 1,177s total across GPU 0 (`1.45 GiB`) + GPU 1 (`1.32 GiB`) |
| V8b | **Unrouted steering hijacks factual prompts** (confirms AxBench instruct-decay & proves MoSV's router is load-bearing) | ✅ | At L8 `c=0.5` (best narrative), factual prompts ("how a refrigerator cools food") were completely hijacked into fiction (`fac clean_narr=0.440–0.552` vs `0.000` unsteered/random) |

### From the literature deep-read (7 papers, full text)

| ID | Claim | Verdict | Evidence |
|---|---|---|---|
| V9 | Plain prompting beats **all** representation-steering methods on matched conditions (AxBench: 0.894 vs best steering 0.543 ReFT-r1, 0.239 DiffMean, 0.165 SAE) | ✅ (lit) | `LITERATURE_NOTES.md` §A1 |
| V10 | Detection quality (AUROC) does **not** predict steering ability (DiffMean: best AUROC 0.942, near-worst steering 0.239) | ✅ (lit) | §A1 |
| V11 | Decoding-time truthfulness methods (DoLa/ITI/contrastive) are net **negative** on instruction-tuned models under strict controls (−1 to −2 pp); famous gains were base-model ceiling effects | ✅ (lit) | §A2 (ICANN 2026) |
| V12 | Evaluation without rigor is uninterpretable: contamination inflates gains up to 6×; a single judge can flip sign (+1 vs −21); ±2 pp is below the noise floor (MDE 4.8 pp @ N=200) | ✅ (lit) | §A2 |
| V13 | Inference-time injection without steering-training fails on ~1/3 of concepts (Steerling negative result) → training-time steering is load-bearing | ✅ (lit) | §B3 |
| V14 | Baked-in experts (MoSV's GGUF form factor) forfeit steering's reversibility advantage → must be versioned PEFT artifacts with regression tests | ✅ (lit) | §A3 (ACL 2026 position) |
| V15 | Adversarially-robust steering requires native control channels: Mancelle keeps 92% of concept score under GEPA suffix attacks vs 26% (prompt steering); RL red-team breaks 2/37 vs 21/47 concepts | ✅ (lit) | §B4 |

### Refuted / corrected along the way

| ID | What was believed | Corrected by |
|---|---|---|
| R1 | "α ∈ {2,4,8} is a reasonable steering sweep" | ❌ exp1 collapse — alphas must be fractions of μ_l (EPFL calibration). Fixed in exp1b. |
| R2 | "transformers forward hooks are safe for steering" | ❌ v5 GradientCheckpointingLayer breaks return-value hooks → monkey-patch `layer.forward` instead (capture-only hooks remain safe). |
| R3 | "A 30 s foreground probe can validate the script" | ❌ CPU sweeps exceed foreground caps; exit 124 kills the run. Background + notify only. |

---

## 3. Hypotheses ledger

| ID | Hypothesis | Status | Test that decides it |
|---|---|---|---|
| H1 | A calibrated dose window c ≈ 0.25–0.50 exists where narrative behavior rises monotonically before collapse | ✅ CONFIRMED | `exp_dual_gpu_validation`: L8 rises `0.27→0.35→0.52→0.67→0.78` (`c=0.05..0.50`, `0%` collapse) then collapses at `c=1.0` (`100%`) |
| H2 | The optimal steering layer is shallower than both the deepest layers and the peak extraction-separation layer (`L20`) | ✅ CONFIRMED | `L8 c=0.5` (`0.782` peak narrative) and `L12 c=0.35` (`0.549`, better prompt fidelity) beat L24 (`0.424`) and L26 (`0.456`) |
| H3 | A single contrastive vector generalizes across held-out neutral prompts | ✅ CONFIRMED (with caveat) | Generalizes strongly to held-out neutral prompts (`0.308 → 0.782`), but **bleeds into factual prompts** without a router (`V8b`) |
| H4 | Training-time steering (PPS-style: inject ε·v during LoRA finetune) produces more robust behavior change than inference-time steering | ⏳ UNTESTED | Stage-1 experiment: PPS on Qwen3-0.6B/2B (now GPU-viable in minutes!) |
| H5 | Degeneration guards detect over-steering earlier/cheaper than behavioral metrics | ✅ CONFIRMED (with `rep4_rate`) | `rep4_rate` + `distinct2` catch both phrase loops and token collapse |
| H6 | MoSV's routed experts ≈ a trained, routed version of ReFT-r1-style per-concept steering; adding an inference-time steering layer (E1 runtime α) covers the reversibility gap | 🟡 STRONGLY MOTIVATED | `V8b` proves unrouted steering hijacks factual prompts → routing is mandatory |
| H7 | The "story direction" is a low-dimensional, layer-stable feature (not prompt-idiosyncratic noise) | ✅ CONFIRMED | Split-half cosine `0.877–0.918` across all 7 layers; adjacent cross-layer cosine `0.777–0.884` |
| H8 | Random/shuffled vectors at the same norm do NOT produce story behavior (specificity control) | ✅ CONFIRMED | Best random (`0.358`) and best shuffled (`0.348`) stay at baseline (`0.308`) and `0.000` factual bleed vs story (`0.782` / `0.440`) |
| H9 | Evaluation rigor floor (OOD data, ≥2 judge families, bootstrap CIs, ≥3 seeds, CoT baseline, guard metrics) is necessary for any claimed steering win | ✅ ADOPTED as protocol | applied to exp2+ and the paper |
| H10 | CPU-only is sufficient for a credible *small-model* steering study (extraction, decoding-time, PPS LoRA); native-channel pretraining (Mancelle-style) is NOT | 🟡 SUPPORTED for the first half | Stage-1 PPS run timing; Stage-2 needs a GPU night window (user approval) |

---

## 4. Experiment status board

| Exp | What | State | Notes |
|---|---|---|---|
| exp1 | Contrastive extraction + naive dose sweep | ✅ COMPLETE | `results/exp1_*.json` + `.npz`; verdicts V1–V4, V6 |
| **exp1b** | **Calibrated dose-response sweep (CPU)** | ⚠️ **SUPERSEDED** | Audit found 4/4 prompts at `c=0.5–0.75` were sentence-looping (missed by `max_run`); replaced by `exp_dual_gpu_validation.py` |
| **exp_val** | **Dual-GPU controlled validation (7 layers × 8 doses × 3 arms + baselines + geometry)** | ✅ **COMPLETE** | `results/exp_val_dual_gpu_qwen3_06b.json` (19.6m, `1.45/1.32 GiB` VRAM); decides H1, H2, H3, H5, H7, H8 + factual-bleed (`V8b`) |
| exp2 | Layer sweep (CPU) | ⚠️ **SUPERSEDED** | Covered with fixed EPFL scaling + controls inside `exp_val` |
| exp3 | Composition / interference (story × politeness vectors) | ⏳ READY FOR DUAL-GPU | Can run on dual GPUs in ~10 min |
| exp4 | Geometry + specificity controls | ✅ **COMPLETE (in exp_val)** | Split-half cos `0.88–0.92`, random & shuffled arms complete |
| exp5 | YaPO-style preference-vector probe | ⏳ NOT WRITTEN | optional stretch |
| Stage-1 | PPS training-time steering on 0.6B/2B | ⏳ DESIGNED | recipe §B2; CPU-viable; decides H4 |
| Stage-2 | Mancelle-style control channel (400M-class) | ⏳ DESIGNED | needs GPU window + user approval |

---

## 5. Artifact map

| File | What |
|---|---|
| `steering_lab/RESEARCH_STATUS.md` | **this document** — verdicts, hypotheses, status board |
| `steering_lab/RESULTS_LOG.md` | chronological lab notebook (per-experiment detail) |
| `steering_lab/LITERATURE_NOTES.md` | 7-paper distillation: exact recipes, hyperparameters, eval-rigor floor |
| `steering_lab/METHODS_MATRIX.md` | alternative-methods survey with feasibility status (✅/🧪/⛔) |
| `steering_lab/README.md` | lab setup + how to run |
| `steering_lab/exp1_contrastive_steering.py` | extraction + naive sweep (hardened: npz + incremental writes) |
| `steering_lab/exp1b_dose_response.py` | calibrated dose-response sweep + guards |
| `steering_lab/exp2_layer_sweep.py` | layer sweep (⚠️ alpha convention fix pending) |
| `steering_lab/results/` | exp1 json + npz, exp1b json (partial, growing) |
| `MoSV-Mixture-of-Steering-Vectors/docs/STEERING_RESEARCH_2026-12.md` | survey mapped to MoSV: Track A (E1–E7) + Track B (S1–S3) |
| research notes #1, #2 (research_notes plugin) | persistent summaries of the two literature batches |
| skill `activation-steering` | procedures + pitfalls (transformers v5 hook bug, background discipline) |

---

## 6. Next actions (ordered)

1. **Await exp1b completion** (notification-driven) → full dose-response curve → finalize V5/H1.
2. **Fix exp2's alpha convention** to EPFL scaling (c-fractions, not multiples) before launch — same bug class as exp1.
3. Launch exp2 (layer sweep) → decides H2.
4. Write exp4 controls (random-vector arm) → decides H8 — *mandatory* per literature before any steering claim.
5. Draft paper skeleton from `LITERATURE_NOTES.md` + verdicts above (related work, methods, exp1/1b results, planned stages).
6. Stage-1 PPS run on 0.6B (CPU) when user confirms; Stage-2 only with GPU window approval.

## 7. Open questions for the user

- Q1: Windows Update active hours — set via registry to protect long runs, or leave manual? (asked Dec 13, unanswered)
- Q2: Paper target venue/format once Phase 1 data lands (workshop paper vs internal tech report)?
- Q3: Stage-1 PPS uses Qwen3-0.6B (fast, CPU) or Qwen3.5-2B (stronger, still CPU-feasible, ~3× slower)?