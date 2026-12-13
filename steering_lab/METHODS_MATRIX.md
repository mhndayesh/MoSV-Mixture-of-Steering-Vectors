# Methods matrix — LLM behavior control (verified 2026-12-12)

Survey of *all* credible control families, not just activation steering. Status column:
✅ = demonstrated in literature, 🧪 = queued for our CPU experiments, ⛔ = not feasible on this
machine (needs GPU scale).

## 1. Inference-time, activation space (add vectors)

| Method | Training needed? | Composable? | Key evidence | Our status |
|---|---|---|---|---|
| **CAA / ActAdd / mean-difference** (RepE, Panickssery 2024, arXiv 2308.10248) | No (prompt pairs only) | Additive, interferes | Works on sentiment/topic/style; the baseline everyone must beat | 🧪 exp1/exp2 running |
| **FGAA** (arXiv 2501.09929) | No + SAE | Sparse-feature filtered | Beats CAA, SAE-decoder, SAE-TS on Gemma-2-2B/9B; density+BOS+top-k filtering is the trick | queued after exp2 |
| **YaPO** (arXiv 2601.08441, code public, AMD script) | Yes (DPO-style, vector only) | Sparse codes | Reference-free, faster+more stable than dense vectors, no MMLU degradation; cultural alignment | 🧪 exp5 design |
| **SAS** (arXiv 2503.00177) | No + SAE | Feature-level | Contrastive prompt-pairs → sparse features; scaling SAE improves monosemanticity | reference |
| **Conceptors** (arXiv 2410.16314, code public) | No | **Boolean AND/OR beats additive** | Ellipsoidal soft projections; composite tasks beat vector-mean combination | 🧪 exp3 design |
| **Persona algebra / PERSONA-FLOW** (ICLR 2026 Feng et al.) | No | Scalar=add/sub intensity (r>0.9 linear), FLOW predicts coefficients from context | Training-free ≈ SFT on PersonalityBench; FLOW is effectively a learned router — validates MoSV's router design | informs MoSV E5 |
| **Interference-aware composition** (EMNLP 2026 findings) | — | vectors collide/override | motivates orthogonalization before stacking | 🧪 exp4 |
| **ITI** (Li et al. 2023) | No (probe directions) | — | +32.6pp TruthfulQA-style gains reported | reference |
| **USteer** (arXiv 2609.38962) | No | dynamic per-token | confidence-gradient steering, training-free hallucination reduction | reference |

**⚠ AxBench (arXiv 2501.17148):** simple mean-difference/probe baselines *outperform* SAE
steering on real control tasks. Rule: every fancy method must beat the plain baseline on the
same concept before adoption.

## 2. Decoding-time, logit space (training-free, no vectors)

| Method | What | Evidence | Limit |
|---|---|---|---|
| **DoLa** (Chuang, ICLR 2024) | final-layer logits − premature-layer logits | +12pp TruthfulQA (LLaMA-7B) | per-token cost; weak on high-confidence errors |
| Contrastive decoding | expert vs amateur model logits | large factuality gains | needs 2 models |
| Learned logit adapters | small trained logit modifier | competitive, cheap | needs training data |
| **Alignment Paradox** (arXiv 2609.32617) | — | — | test-time defenses remove only 5–8% of high-confidence hallucinations; overconfidence forms in late layers (l/L ≥ 0.85) |

MoSV angle: these compose with baked-in experts (orthogonal intervention points: residual
stream vs logits). llama.cpp fork already patches weights; a logits processor is a smaller change.

## 3. Weight space (bake behavior into parameters)

| Method | What | Evidence | MoSV relation |
|---|---|---|---|
| **Task arithmetic** (Ilharco 2212.04089) | τ = θ_task − θ_base; add/negate/analogy | toxicity negation, skill addition without prompting | MoSV experts ≈ learned low-rank task vectors; a "delta-weight expert" mode is the cheapest variant |
| **TIES / DARE merging** | sign-conflict resolution; 90–99% sparsification | multi-task merges rival ensembles | merging *per-topic* fine-tunes → one model without a router |
| **Task Vectors for LLM Behavioral Control Training** (NeurIPS 2026) | behavioral control via task vectors | — | direct competitor/complement to experts |
| **From Weights to Activations** (ACL 2026, Ostermann) | steering vs PEFT comparison | deep-read in progress (subagent) | positions MoSV in the literature |
| Full/LoRA SFT | behavior via fine-tuning | gold standard, expensive | MoSV's distillation path |

## 4. Training-time steering (the model learns to be steered)

| Method | Recipe | Scale shown | CPU/small feasibility |
|---|---|---|---|
| **PPS** (arXiv 2604.16423) | add trait vector during training → gradient shifts, trait attenuates | 7B-class | 🧪 design now, run needs GPU night |
| **Preventative CPT** (EPFL 2605.13329, code public) | extract vectors early in pretraining; inject/filter docs during continued pretraining | OLMo-3-7B | S1 — cheapest credible path |
| **Steerling phases** (arXiv 2608.07594) | token-level concept tags; respond+express losses interleaved (4×90 steps) in mid-training | 8B diffusion LM; ablation at 10B tokens | S2 — 0.6B–1B reproduction plausible |
| **Mancelle control channel** (arXiv 2611.32199, code+data+weights public) | read-only feature channel, cross-attention, L_LM + 0.1·L_feat; self-conditioning at inference | 3B + 400M reproduction | S3 — 400M on GPU nights |
| Representation Bending (ACL 2025) | move natural states to safer region | safety | alternative guard for safety topics |

## 5. Out of scope (facts, not behavior)
ROME/MEMIT knowledge editing — wrong tool for style/habit control; noted for completeness.

## Rigor checklist (what "Harvard level" demands of our experiments)
1. **Baseline-first**: every method vs plain mean-difference on the same concept (AxBench lesson).
2. **Held-out test prompts** disjoint from extraction prompts (MoSV gate discipline).
3. **Behavioral metric + raw samples** stored (metrics hide degeneration).
4. **Guard metric**: fluency/capability preservation (perplexity on neutral text, or a fixed eval set).
5. **Multiple alphas/layers/seeds**; report means and spread, not single runs.
6. **Ablations**: which layer, norm-anchoring on/off, vector sign, composition order.
7. **Threats to validity** written down (judge noise, vocab-match metric limitations).