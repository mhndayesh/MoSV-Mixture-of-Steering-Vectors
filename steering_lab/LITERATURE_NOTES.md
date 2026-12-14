# Literature notes — steering & behavior control (deep-read distillation, 2026-12-12)

Distilled from full-text extraction of 7 papers by two research subagents. These are the
working references for the small-model steering study and the MoSV enhancement program.
Raw subagent outputs: `~/.hermes/profiles/ai-researcher/cache/delegation/subagent-summary-*.txt`.

---

## A. The cautionary trio (what NOT to believe about steering)

### A1. AxBench (arXiv 2501.17148, Wu/Geiger/Jurafsky/Manning/Potts)
500 synthetic concepts, Gemma-2-2B/9B-it, 12+ methods, matched conditions.
**Steering scores (harmonic concept/instruct/fluency, 0–2):**
Prompt **0.894** > LoReFT 0.741 > SFT 0.676 > LoRA 0.615 > ReFT-r1 0.543 > DiffMean 0.239 > SAE 0.165 > SAE-A 0.157 > LAT 0.127 > PCA 0.105 > Probe 0.098 > SSV 0.026.
- Winrate vs SAE: prompting 94.5%, LoReFT 89%, DiffMean 58.7%, SAE 50%.
- **Detection ≠ steering**: DiffMean best AUROC (0.942) but near-worst steering (0.239).
- **Instruct-following decays monotonically with α for every method** — no free lunch on the dial.
- SAE supervised feature selection made steering *worse* (0.157 < 0.165).
- Per-concept α is a real deployment cost (selected on held-out judge-scored split).
**Rule for us:** every MoSV experiment must beat (a) plain greedy, (b) ≥2 decoding settings,
(c) prompted control, (d) a LoRA/LoReFT baseline — before claiming a steering win.

### A2. Controlled decoding-time truthfulness study (arXiv 2606.12160, ICANN 2026)
15 methods × 5 models (1B–70B) × 3 benchmarks, six-control framework.
- **Headline reversal:** learned logit adapter +7.5pp (standard protocol) → **−2.0pp (p=.23)** under strict controls.
- On instruct models: DoLa −1.0, ITI −2.0, contrastive decoding −2.0, HiddenSteer −6.0, LoRA −10.0.
  (Original gains — ITI +32.6pp, DoLa +12pp — were on *base* models with 2–33% baselines: ceiling effect.)
- Only significant winners: **self-critique +3.1pp (p=.021)** and **CoT +5.6–19pp** (deliberative, not token-level).
- Contamination: in-domain training inflates gains up to **6×**; 27% test overlap → −1.5pp.
- **Judge sign-reversal:** same outputs, +1.0 (Llama-70B default prompt) vs **−21.0** (Qwen-235B); phrasing alone shifts absolutes 7pp.
- Power: MDE 4.8pp at N=200/80%; seed noise ±1.3% — ±2pp "gains" are unmeasurable.
- 43-config × 10-dim hyperparameter ablation: downstream confined to a 4pp band — tuning cannot fix a wrong regime.
**Rule for us:** OOD data with reported overlap %, ≥2 judge families + prompt variants, paired
bootstrap CIs (≥1000 resamples), ≥3 seeds, length-matched + non-refusal subsets, CoT baseline.

### A3. ACL 2026 position paper (Ostermann et al., "From Weights to Activations")
- Steering = first-class adaptation paradigm; 9 criteria (reliability, generalization, specificity,
  data/compute efficiency, composability, usability, reversibility).
- Field shift: steering papers 3%→7% of adaptation work (2020→2025); FFT 83%→22%; prompting →62%.
- Family ratings: difference-based = best specificity/efficiency; **optimization-based (ReFT/ReFT-r1)
  = only family with reliability+generalization+specificity all positive**; dictionary/SAE = worst
  data-efficiency and composability. Usability rated 0 for ALL steering families (no tooling, no
  vector libraries, manual layer choice).
- Open challenges: entanglement/superposition bleed, steering×alignment interaction, composition
  beyond vector addition, no stability guarantees.
**Implication for MoSV:** baked-in GGUF experts *forfeit reversibility* — treat each expert as a
persistent, versioned PEFT artifact with regression tests; keep an inference-time steering layer
only for reversible/contextual control and user-facing A/B.

---

## B. The training-time recipes (exact, reproducible)

### B1. EPFL persona vectors (arXiv 2605.13329; code: epfl-dlab/pretraining_persona)
- **Extraction:** v = mean(acts | trait-eliciting) − mean(acts | trait-suppressing) over generated
  tokens, layer l; generations judge-filtered on trait + coherence (0–100) before averaging.
  20 prompts × 5 phrasings = 100 generations per persona. Base models: third-person character
  framing ("Alex operates with intent to cause harm…") + hypothetical situation.
- **Norm-calibrated steering:** `h_l ← h_l + c · μ_l · v/‖v‖₂`, μ_l = mean last-token residual norm
  at layer l → c is a fraction of local activation norm, transfers across checkpoints/models.
- c values: evil/sycophantic 0.5, impolite 0.5–0.75, humorous 0.3 (7B, layers 16/20).
- Vectors emerge within **0.22% of pretraining** and still steer post-trained instruct models.
- Controls they used: random Gaussian direction + label-shuffled vectors at same magnitude (must fail).
**CPU feasibility: full.** ~100 filtered generations + forward passes + additive decoding.

### B2. PPS — preventative steering (arXiv 2604.16423)
- **Recipe:** frozen vector v (extraction as B1) added at ONE layer's output during finetuning:
  `h̃_l = h_l + ε·v`, all positions; ε=2 main; layer 20/28 (≈71% depth); v removed after training.
- Training: **LoRA rank 64 / α 128 / dropout 0.05 on all linear projections**, AdamW lr 1e-5,
  wd 0.01, 3% warmup linear, 3 epochs, eff. batch 32, seq 512, bf16.
- **Strength calibration — the all-caps protocol:** finetune on evil data with an all-caps variant;
  pick the weakest defense still passing ≥50% of undefended capitalization (prevents "defense" that
  is really capability damage). ε=2.0 → 50.8% vs defenseless 99.4%.
- Results: prevents trait acquisition (Medium evil: PPS 1.3 vs defenseless 34.3 on 0–100) AND
  **removes pre-existing traits** (−61.0 vs IP −0.7), graded by ε (8.9 at ε=0.5 → 88.4 at ε=9).
- Mechanism: concentrated gradient shift cosine(−dL/dh, v) flips amplifying→attenuating;
  PPS can *raise* training loss on trait data while defending (fine).
- Random/Gaussian or wrong-trait vectors do NOT work (98%/95% of defenseless expression retained) —
  the vector must be the right direction.
**CPU feasibility: highest of all.** LoRA finetuning of 0.6B–1B on a few thousand examples =
GPU-hours, CPU overnight-to-few-days. This is Stage 1 of our plan.

### B3. Steerling steering-phases (arXiv 2608.07594)
- **Key negative result:** a model pretrained without injection exposure treats γ·K_c injection as
  OOD — **~1/3 of concepts never activate at any strength**. Steering training is load-bearing.
- **Steering-phase losses** (interleaved 4×90 steps right after warmup, token-level concept tags,
  ~400M tagged tokens, λ=1 each):
  - `L_respond = −(1/|I|) Σ_{t∈I} log k_{c,t}` (bottleneck activation → 1 at attributed positions)
  - `L_express = −(1/|I|) Σ_{t∈I} log( Σ_{y∈T_c} e^{ℓ_{t,y}} / Σ_{y∈V} e^{ℓ_{t,y}} )`
    (T_c = concept-lifted vocabulary: freq in tagged chunks ÷ corpus freq)
- Injection: `h ← h + γ·e_c` for all layers ≥ L_inj at every attributed position;
  γ = τ / max_y (e_cᵀ W_y) — calibrated by target max-logit-shift τ.
- Suppression: γ<0 + ReLU-gated logit mask `ℓ_v ← ℓ_v − s·ReLU(a_c[v])`.
- Pretraining stack (if from scratch): masked-diffusion CE on bottleneck + OR-aggregated concept BCE
  + reconstruction MSE + HSIC-linear independence (all λ=1); uniform masking (their Gaussian
  curriculum 0.2→0.8 was too aggressive at scale — MMLU peaked mid-run); teacher forcing annealed.
- Results: steering benchmarks improve (harmonic 1.088→1.189), LM Harness unchanged; interpretability
  scales *with* capability across 3 orders of magnitude.
**CPU feasibility: losses prototypable at toy scale; real run = GPU-weeks (their own ablation at
1.5B/20B tokens is the template).** Atlas annotation (33,732 concepts) → replace with a few hundred
curated concepts tagged by local LLM.

### B4. Mancelle conditional pretraining (arXiv 2611.32199; code d0rbu/mancelle; data on HF)
- **Two losses:** `L = L_LM + 0.1·L_feat`.
  - L_LM: conditional next-token over segment-split docs, conditioning on feature tokens f_{≤j}
    (ternary {−1,0,+1} over a conditioning vocabulary D).
  - L_feat: linear FP head on final residual, max-pooled per segment, multi-label BCE against the
    NEXT segment's SAE-feature activation vector → at optimum the head predicts conditional firing
    rates, enabling autoregressive self-conditioned generation.
- **Conditioning vocabulary:** 65k SAE on gemma-3-4b-pt layer 22 → frequency filter (≥0.001%,
  ≤50% of segments) → quality filter (descriptions) → two-stage clustering → **M=844 units covering
  7,208 features, ≤100 active units per segment**, each with a natural-language description.
- **Splicing p=0.15 of segment boundaries is LOAD-BEARING** (ablation: without it the model infers
  conditioning from context → steering becomes bypassable).
- Model 400M: 12/12 enc/dec layers, hidden 768, 6 heads, MLP 3,072, ctx 1,024, feature vocab 2,074,
  SVD-projection init of feature embeddings; one-way cross-attention at every decoder layer
  (token stream reads but never writes the channel).
- Training: 9.8B FineWeb-Edu tokens, 54,600 steps, 524,288 tok/update; Muon (matrices) + AdamW
  (embeddings/heads), β=(0.8,0.95), LR scaled by √(B/524288).
- **Robustness (the decisive result):** GEPA adversarial suffixes — Mancelle keeps 92%/88% of
  concept score vs 26% (prompt steering on Qwen2.5-3B) / 19% (SmolLM3-3B); RL red-team (40 steps)
  breaks 2/37 concepts vs 21/47 (Prompt SFT) and 11/33 (SteerLM). Soft-prompt attacks: 81–92%.
  Vulnerability: attacks writing directly into value embeddings remove most steering.
- Capability cost small (ChatCORE 0.317 vs Pythia-2.8B-SFT 0.338); steers stronger than
  DiffMean/LinearProbe/LoRA/Prompt on parameter-matched Pythia-2.8B.
**CPU feasibility: the 400M recipe is the direct template; pretraining needs a 16GB GPU for
days-weeks (or 1–3B tokens for a fast proof). CPU-feasible parts: SAE + conditioning-vocabulary
construction, SFT stage, ALL evaluation (concept scores, baselines, attacks).**

---

## C. Synthesis → our program

### Cheapest credible path to "trained-with-steering" (ranked)
1. **PPS Stage 1 (days):** extract 1–4 behavior vectors (B1 recipe) on Qwen3-0.6B/2B → LoRA
   finetune (B2 recipe) with ε·v injected at ~60–75% depth → all-caps-style collateral calibration
   → judge-scored evaluation + gradient diagnostic cosine(−dL/dh, v). CPU-viable end to end
   (0.6B, tiny data); GPU-hours if a night window opens.
2. **Mancelle Stage 2 (weeks, GPU):** continue-pretrain a 0.6B base with an added encoder +
   one-way cross-attention control channel, L_LM + 0.1·L_feat, own-activations SAE (few-hundred
   units), spliced FineWeb-Edu subset 1–3B tokens; replicate their 400M-vs-matched-control design.
3. **Steerling Stage 3 (research):** concept-bottleneck pretraining + respond/express steering
   phases — only if Stage 2 shows native-channel steering is the product direction.

### Cross-paper design rules
- Inject at ~60–75% relative depth; single layer for additive, all-layers≥L_inj or dedicated
  channel for native.
- **Always norm-calibrate** (μ_l residual-norm scaling, EPFL) or logit-shift-calibrate (γ, Steerling);
  never compare raw unnormalized additions.
- Steerling's respond+express is the only recipe that trains the model to OUTPUT in response to
  injection — inference-time-only steering fails on ~1/3 of concepts.
- Mancelle's splicing (15%) is load-bearing for robustness; PPS's all-caps protocol is the only
  calibrated strength protocol available.
- Evaluation floor (from A): OOD data + multi-judge + bootstrap CIs + 3 seeds + CoT baseline +
  guard metrics (instruct-following/fluency/informativeness harmonic) + α-degradation curves.

### What this means for MoSV specifically
- AxBench's winners (prompting, LoReFT, SFT) are all *weight/context-space* — MoSV's baked experts
  are in the right family; the literature says activation-addition alone is the weak family.
  MoSV's router+experts ≈ a trained, routed version of what ReFT-r1 does per-concept.
- The baked GGUF forfeits reversibility → version experts, regression-test them (A3).
- AxBench's monotone α-decay → E1 (runtime alpha) must ship with a measured degradation curve,
  not just a knob.
- Mancelle's adversarial-robustness suite (GEPA suffixes, soft prompts) → adopt as the E7 test set.
- PPS → E4: inject the AI-prose-habit vector with ε<0 during expert SFT; measure the gradient
  shift cosine(−dL/dh, v_habit) as the cheap training-time diagnostic.