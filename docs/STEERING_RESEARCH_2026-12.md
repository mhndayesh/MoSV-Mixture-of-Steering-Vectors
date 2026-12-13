# Steering research survey & enhancement roadmap (2026-12-12)

Research pass over the 2025–2026 activation-steering literature, mapped onto MoSV's current
architecture, with two tracks: **Track A** = enhance the existing repo, **Track B** = training
an AI *with steering built in* (from scratch / mid-training). Every claim below cites the paper
or repo it came from.

---

## 1. Where MoSV sits in the literature

MoSV today = **frozen base + per-token routed MLP experts at 3 layers + supervised distillation
of "told" answers + GGUF export**. In the 2025–2026 taxonomy that places it in an unusual and
strong niche:

| Approach class | Representative work | MoSV relation |
|---|---|---|
| Inference-time fixed vectors (difference-of-means, CVA) | RepE survey (arXiv 2502.17601), RepE original | MoSV v1–v3 were this; experts replaced them |
| Inference-time learned/composable interventions | YaPO (arXiv 2601.08441), BiPO, SAS (arXiv 2503.00177), RePS (arXiv 2505.20809) | Closest intellectual neighbors; YaPO/BiPO learn *vectors* from preferences, MoSV learns *networks* |
| Sparse (SAE/crosscoder) steering | SAIF (arXiv 2502.11356), YaPO, S2S (arXiv 2611.33640) | MoSV has no sparse basis — main identified gap (see E2) |
| Steering baked into weights at export | MoSV `mosv.build`, in-place GGUF patching | **MoSV is ahead here** — most steering papers stop at runtime hooks |
| Training-time steering (preventative / conditional pretraining) | PPS analysis (arXiv 2604.16423), Steerling-8B (arXiv 2608.07594), Mancelle "Steerable by Design" (arXiv 2611.32199), EPFL pretraining_persona | This is Track B; MoSV currently has none of it |

Two literature findings validate MoSV design choices and one warns against a plausible upgrade:

- **Steerability emerges mid-training and is layer-specific** — *Linear Steerability in Language
  Models* (EMNLP 2025 Findings). Concepts become linearly separable in hidden space at distinct
  training stages per concept. → Supports MoSV's choice of a few middle/late layers (Qwen 9/18/27)
  rather than "steer everywhere"; also predicts *different topics want different layers* (a
  per-topic layer choice is untested in MoSV).
- **Persona/trait vectors are stable and extractable very early in pretraining** — EPFL,
  *Tracing Persona Vectors Through LLM Pretraining* (arXiv 2605.13329): directions formed within
  0.22% of OLMo-3 pretraining and still steer post-trained instruct models. → Training-time
  intervention with these vectors (their preventative-steering experiment) reduced harm with
  negligible perplexity cost. Directly relevant to Track B.
- **⚠ AxBench (arXiv 2501.17148, Wu et al. incl. Manning/Potts):** simple baselines (mean
  difference, classifier-based directions) *outperform* SAE-feature steering on real control
  tasks. → Do **not** assume "add an SAE" automatically improves MoSV. Any sparse-basis upgrade
  (E2) must be gated against a plain contrastive-mean-difference baseline on the same topics —
  exactly the discipline MoSV already uses with its gate.

---

## 2. Track A — enhancements to the existing repo

### E1. Inference-time steering strength (runtime alpha) — *quick win*
**What:** experts currently bake one magnitude into the GGUF. The literature's biggest usability
win is a *runtime* knob: `steering_scale` per expert, 0 = plain model, so users can A/B and dial
behaviors without re-exporting.
**How:** `mosv.build` already patches experts into GGUF byte-exact (`gguf_qwen3.patch_inplace`,
0.04s). Add a per-expert `alpha` tensor + llama.cpp-side hook, or the simpler route: export
K GGUF variants (alpha ∈ {0.5, 1.0, 1.5}) and document a sweep in `mosv.compare`.
**Why first:** zero research risk, immediate product value ("make it useful"), and gives every
future Track-A/B experiment a free dial.

### E2. Sparse feature basis for experts & router — *medium, gated*
**What:** experts are dense 3×(128×2560) MLPs; router is a linear probe on dense states. Superposition
entangles concepts, which is exactly what SAE-space steering fixes: **SAS** (contrastive
prompt-pairs → feature selection → sparse steering), **YaPO** (reference-free DPO-style
optimization of *sparse* steering codes, faster + more stable than dense vectors, no MMLU
degradation, code at github.com/MBZUAI-Paris/YaPO), **SAIF** (SAE framework for instruction-following).
**How:** train a TopK SAE (their infra already streams activations to disk for router fitting)
at layers 9/18/27; (a) router reads SAE codes instead of dense states — likely sharper `none`
boundaries on the hard-negative suite; (b) expert output constrained to SAE decoder subspace.
**Gate rule (from AxBench):** ship only if it beats the same experts on a dense contrastive-mean
baseline per topic. YaPO's DPO-style loss is the cheapest to borrow and composes with existing
`pretrain_stages.py --stage dpo`.

### E3. Preference-optimized experts instead of told-answer distillation — *medium*
**Problem MoSV already documented:** F-12 — experts copy the base model's *told* answers, so rule
costs transfer into weights (email guard 42→34). The gate mitigates; the literature's cleaner fix
is preference learning: **BiPO/YaPO** learn steering directly from (chosen=rejected) pairs, and
MoSV already has `--stage dpo`. Generate pairs as (expert-steered answer vs plain answer) on the
*same* prompt, judge, DPO the expert. This removes the "told-answer style bleed" failure mode at
the source instead of filtering it.

### E4. Preventative steering as a training-time guard — *medium*
**PPS mechanism** (*Shifting the Gradient*, arXiv 2604.16423): adding a trait vector *during
training* shifts the activation gradient so the weights stop encoding the trait; unlike
inoculation prompting it can also *reduce* pre-existing expression. Applied to MoSV: during
expert SFT, add the measured **AI-prose-habit vector** (MoSV already measures this: −93%/−96%
habit reduction is its headline metric!) with negative sign into the expert layers, so the expert
is trained *against* the habit direction rather than only imitating good answers. Cheap to test:
extract habit vector with the existing gate machinery (told vs plain pairs), then
`+α·v_habit` with α<0 in `sft_experts.py` forward. Tooling exists: **deepsteer**
(github.com/deepsteer/deepsteer) is a PyTorch-native training-time monitor/steering toolkit,
LoRA-compatible — worth reading even if MoSV keeps its own kernels.

### E5. Multi-vector composition & a vector library — *medium*
MoSV routes to one expert (soft top-2). The frontier treats vectors as a *library*: compose,
interpolate, and **transfer across models**. **TransLatent** (arXiv 2612.09098): a shared
coordinate frame for residual-stream geometry gives cross-model steering at 97% of within-model
score; **Cross-architecture steering transfer** (arXiv 2608.05164): 71% win rate transferring
SAE vectors between independently trained models ≥1.7B; **crosscoder model diffing**
(arXiv 2602.11729) translates vectors across architectures. For MoSV: a `vectors/` store of
named topic vectors (per layer, norm-anchored like `Steer.clamp_norms_`) that the router composes
with weights, so users stack "story + arabic + concise" instead of retraining per combination.
This is the biggest *usability* unlock after E1 and matches the "make it useful" goal.

### E6. Per-topic layer placement — *small experiment*
EMNLP 2025 steerability-emergence result implies each topic has an optimal layer window. MoSV
fixed 9/18/27. Experiment: for 3 topics, sweep expert layer ∈ {6, 12, 18, 24, 30} with everything
else fixed; expected finding: style topics prefer late layers, structural topics (POV, dialogue)
prefer mid. Cheap with existing train/compare loop.

### E7. Robustness: counter-steering & adversarial checks — *small*
Mancelle (2611.32199) shows prompt-based and activation steering get *defeated* by adversarial
counter-steering; conditional-pretraining models withstand it. For MoSV-as-a-product: add a
`compare` mode that tries to override an expert's behavior with hostile system prompts and
reports override rate. Also worth borrowing **Representation Bending** (ACL 2025 Findings) for
safety topics: instead of adding a "safe" vector, train the model's natural states to land in a
safer region — relevant if MoSV topics ever include refusal/safety behavior.

---

## 3. Track B — training an AI *with steering* (from scratch)

The 2026 state of the art says: steering bolted onto an after-the-fact model works, but
**steering-aware training produces models that steer harder, more fluently, and resist
counter-steering**. Three concrete recipes, in ascending ambition:

### S1. Preventative-steering continued pretraining — *feasible this quarter*
Recipe proven at 7B scale (EPFL pretraining_persona, code: github.com/epfl-dlab/pretraining_persona):
extract trait vectors from an early checkpoint, then during continued pretraining either
(a) filter high-projection documents or (b) add the vector at layers 12–20 (shift 4σ). Result:
safest model of all interventions, negligible PPL cost. MoSV fit: run on any small open base
(0.6B–4B) with *positive* traits (your topic rules as vectors) instead of harm removal —
"preventative *positve* steering" to bake story/teaching/email habits into the base weights
before the router/experts even exist. Uses `pretrain_stages.py --stage cpt` machinery.

### S2. Mid-training steering phases (Steerling-lite) — *the "from scratch with steering" recipe*
**Steerling-8B** (*Scaling Inherently Interpretable LMs*, arXiv 2608.07594) is the direct answer
to the goal. Their recipe: (1) pretrain with an interpretability objective (concept bottleneck);
(2) mid-train on ~400M **token-level concept-annotated** tokens; (3) interleave short *steering
phases* (90 steps × 4) with two losses — `respond` (injected concept direction must activate at
attributed positions) and `express` (output distribution pushed onto concept-lifted vocabulary
tokens) — plus the normal LM loss; (4) result: steering works at γ=1 single injection, benchmark
capability unchanged. MoSV version at hobby scale: take a **0.5–1B from-scratch or CPT model**,
tag tokens with an LLM using your topic rubrics (the gate's yes/no checks become the tagger),
interleave 4 steering phases into a short mid-training run. The `respond`/`express` loss pair is
~50 lines on top of existing `sft_experts.py` kernels (both are CE losses on logits you already
compute).

### S3. Steerable-by-design architecture (Mancelle-lite) — *research project*
**Mancelle-3B** (arXiv 2611.32199): a *separate control channel* the token stream can read but
never write — an encoder compresses upcoming-text semantics into SAE-derived positive/negative
feature units; the decoder cross-attends to them with a block-diagonal mask; training loss
`L_LM + 0.1·L_feat` teaches the decoder to *rely* on the channel, so the channel is a native
steering handle from step one. At inference the model self-conditions on its own feature
predictions. They reproduced at 400M ("Mancelle-400M") — that's the scale target for this
machine (2× RX 9070 XT). Why it matters: MoSV's router is *inferred* from states that experts
already moved (their own T-002/T-004 notes fight this cascade); a native control channel
eliminates the routing problem entirely — steering becomes "set the channel", no router training,
no cascade, adversarially robust.

### Hardware reality check
**Constraint (user, 2026-12-12): GPUs are reserved for Hermes inference — all agent-side
experimentation is CPU-only with small models.** From-scratch pretraining of a *capable* model
(≥7B, trillions of tokens) is out of reach regardless; what *is* in reach and still honest
"from scratch with steering": **0.5–1B models** (Qwen3-0.6B is already in the local HF cache;
CPU torch works for extraction + steering sweeps at 0.6B/2B scale — see
`../steering_lab/`). Larger training runs (S2/S3 at 400M–1B) would need the GPUs at night
when Hermes inference is idle, or a cloud spot instance.

### Ready-made resources (verified 2026-12-12)
- **Mancelle**: code `github.com/d0rbu/mancelle`, weights HF `d0rb/Mancelle-3B`, *pretraining
  feature data* HF `buckets/henryac/nano-gpt-pretrain-steer`, SFT dataset + eval reproduction
  files in GitHub releases. S3 can start from their data, not just the paper.
- **YaPO**: `github.com/MBZUAI-Paris/YaPO` — full pipeline (on-policy rejected-answer
  generation → DPO-pair dataset → sparse/dense vector training → lm-eval-harness steering
  sweep), **includes an AMD ROCm install script**. E3 can borrow `generate_rejected.py`
  logic directly.
- **deepsteer**: `pip install deepsteer` (Apache-2.0) — `deepsteer.steering` (training-time
  steering, LoRA trainers, curriculum/data mixing), `deepsteer.directions` (mean-diff, LEACE,
  probe-weight directions), `deepsteer.causal` (ablation + steering sweeps), 6 companion
  papers under `papers/`. Installed in `../steering_lab/.venv`.
- **EPFL pretraining_persona**: `github.com/epfl-dlab/pretraining_persona` — S1 recipe code
  (extraction, checkpoint sweeps, preventative steering + document filtering).

---

## 4. Recommended order

| # | Item | Effort | Risk | Payoff |
|---|---|---|---|---|
| 1 | **E1** runtime alpha / GGUF variants | days | none | usability now |
| 2 | **E3** DPO experts (pairs from steered-vs-plain) | ~1 wk | low | fixes F-12 at the source |
| 3 | **E4** preventative habit steering in SFT | ~1 wk | low | compounds with E3 |
| 4 | **S1** preventative CPT on a small open base | ~2 wks | med | habits in weights, no router |
| 5 | **E2** SAE basis, AxBench-gated | ~2 wks | med | router sharpness |
| 6 | **S2** Steerling-lite mid-training at 0.5–1B | 1–2 mo | med | the from-scratch-with-steering paper |
| 7 | **S3** control-channel pretraining (400M) | 2–3 mo | high | native steering, robust |

E1+E3+E4 sharpen the current product line; S1→S2→S3 is the ladder from "steer a frozen model"
to "steering is the model's native language".

## 5. Key references

- RepE survey: arXiv 2502.17601 · AxBench: arXiv 2501.17148 · SAS: arXiv 2503.00177
- YaPO: arXiv 2601.08441 + github.com/MBZUAI-Paris/YaPO · SAIF: arXiv 2502.11356
- IFR via activation steering (Stolfo et al., ICLR 2025): arXiv 2410.12877 · RePS: arXiv 2505.20809
- Representation Bending (ACL 2025 Findings) · Linear steerability emergence (EMNLP 2025 Findings)
- PPS mechanism: arXiv 2604.16423 · deepsteer toolkit: github.com/deepsteer/deepsteer
- Persona vectors in pretraining: arXiv 2605.13329 + github.com/epfl-dlab/pretraining_persona
- Steerling-8B: arXiv 2608.07594 · Mancelle: arXiv 2611.32199
- Cross-model: TransLatent arXiv 2612.09098 · cross-arch transfer arXiv 2608.05164 · crosscoder diffing arXiv 2602.11729
- Awesome list: github.com/ZFancy/awesome-activation-engineering