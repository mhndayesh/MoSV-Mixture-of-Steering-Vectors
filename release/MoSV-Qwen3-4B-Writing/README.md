---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - gguf
  - llama.cpp
  - lm-studio
  - steering-vectors
  - mixture-of-experts
  - mosv
  - qwen3
  - creative-writing
pipeline_tag: text-generation
language:
  - en
---

# MoSV-Qwen3-4B-Writing

**Qwen3-4B-Instruct-2507 with seven small steering experts for creative writing: character, children's stories, poetry,
science fiction, screenplay scenes, general/scene story writing, and worldbuilding.** One GGUF for llama.cpp and
compatible `hy_v3` runtimes (including LM Studio). Research release, trained and verified 2026-12-06.

Part of **MoSV (Mixture of Steering Vectors)**: the base model stays frozen; small experts at three layers (9, 18, 27)
are picked per token by a router, or `"none"`, in which case the model answers as plain Qwen.
Code and full pipeline: [GitHub](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors) ·
this model on Hugging Face: [mhndayesh/MoSV-Qwen3-4B-Writing](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Writing) ·
other models: [MoSV collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb).

Every number on this card comes from
[results/writing_qwen3_4b.json](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors/blob/main/results/writing_qwen3_4b.json)
and [docs/LOCKED_FIXES.md](https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors/blob/main/docs/LOCKED_FIXES.md) (`F-13`, `F-14`).

## What the experts do

Each creative route has its own small gated network (3 matrices of `128 × 2,560` at each of layers 9, 18 and 27);
slot 0 (`none`) is all zeros so ordinary non-creative requests pass through the frozen base model unchanged.

| Expert | Requests it takes | Focus |
|---|---|---|
| **character** | character profiles, backstories, motives, flaws, voices | distinct perspective, concrete habits and contradictions, structured profile or voice |
| **children** | bedtime stories, fables, stories for young children | age-appropriate vocabulary and stakes, clear cause-and-effect arc, gentle ending |
| **poetry** | poems, verse forms, stanzas, refrains | preserved line breaks and stanza form, purposeful imagery and sound, no runaway repetition |
| **scifi** | prose science fiction driven by a speculative rule or mechanism | clear speculative rule and consistent consequence inside the scene |
| **screenplay** | short script scenes (`<= 4,096` tokens) and loglines | `INT.` / `EXT.` sluglines, observable present-tense action, separated character cues and dialogue |
| **story** | standalone prose stories, continuations, scenes, chapters, outlines | direct opening without chat preamble, dramatized scene/dialogue beats, coherent payoff |
| **worldbuilding** | settings, magic/tech rules, institutions, cultures, lore | concrete setting components and interlocking rules without forum/Q&A chatter |
| **none** | math, factual questions, coding, emails, everyday chat | adds zero: tokens pass through plain Qwen3-4B unchanged |

## Results

### 1. Sequential 8-class router (measured with the trained experts active)

Fitted sequentially in RAM (`L9 → L18 → L27`, `mosv/router.py` `fit_sequential_in_ram`) on **13,345** stratified texts
and evaluated on **1,603** held-out texts (**1,560,093** sampled tokens, including **1,300** fit and **151** held-out
answered `none` controls), with separate inverse-frequency class weights for prompt and answer tokens (`F-14`):

| Class | Prompt tokens (layers 9 / 18 / 27) | Answer tokens (layers 9 / 18 / 27) |
|---|---|---|
| **none** | 82.9 / 85.4 / 85.5 % | 97.5 / 99.6 / 99.5 % |
| **character** | 96.4 / 100.0 / 92.1 % | 98.2 / 99.7 / 99.6 % |
| **children** | 76.1 / 98.3 / 98.3 % | 95.7 / 99.9 / 99.9 % |
| **poetry** | 93.5 / 93.6 / 95.8 % | 99.7 / 100.0 / 100.0 % |
| **scifi** | 85.0 / 87.9 / 94.1 % | 78.9 / 87.4 / 88.9 % |
| **screenplay** | 86.3 / 90.0 / 93.7 % | 94.5 / 99.2 / 99.6 % |
| **story** | 70.4 / 85.8 / 82.6 % | 84.1 / 91.1 / 88.4 % |
| **worldbuilding** | 94.8 / 98.2 / 97.8 % | 98.4 / 99.5 / 99.1 % |

- **All three layers pick the same expert (`layers_agree`):** **89.02 %**
- **All three layers pick the same and right expert (`layers_agree_and_right`):** **87.88 %**
- **Weak spots (`< 50 %` accuracy at any layer):** **0**

### 2. Uncapped generation stability (27 diagnostic prompts)

27 authored prompts checked for zero normalized overlap against 156,031 source records (24 creative prompts with
tight format/word-limit constraints + 3 everyday controls), run in `llama-server` Vulkan with Qwen's recommended
sampling (`temperature 0.7`, `top_k 20`, `top_p 0.8`, `min_p 0`, `seed 42`, thinking off) and **no token cap**:

| Checkpoint | Natural stops | Loops | Chat preambles | Mean tokens (non-looped) |
|---|---|---|---|---|
| Plain `Qwen3-4B-Instruct-2507` (`Q8_0`) | **27 / 27** | 0 | 0 | 463.9 |
| Round 1 isolated experts (unbounded) | 22 / 27 | 5 | 0 | 271.1 |
| Joint 44.7k run, 8-class router (before `F-13` norm bound) | 25 / 27 | 2 | 0 | 258.9 |
| **MoSV-Qwen3-4B-Writing** (8-class router + `F-13` norm bound) | **27 / 27** | **0** | **0** | **429.2** |

## Use

The file in this Hugging Face repo is `MoSV-Qwen3-4B-Writing-Q8_0.gguf` (tested locally as
`story-full-20261206-8class-bounded.gguf`: identical bytes and `sha256`).

```
llama-server -m MoSV-Qwen3-4B-Writing-Q8_0.gguf -ngl 99 -fa on --jinja --temp 0.7 --top-k 20 --top-p 0.8 --min-p 0 --typical 1.0 --repeat-penalty 1.0 --presence-penalty 0 --frequency-penalty 0 --top-nsigma -1 --xtc-probability 0 --dry-multiplier 0
```

LM Studio: load `MoSV-Qwen3-4B-Writing-Q8_0.gguf` with an `hy_v3`-capable llama.cpp runtime, and set temperature `0.7`,
top-k `20`, top-p `0.8`, min-p `0`, repeat penalty `1.0` (off).

| | |
|---|---|
| File | `MoSV-Qwen3-4B-Writing-Q8_0.gguf` |
| Trained and tested | 2026-12-06 |
| Released | 2026-12-06 |
| Size | `4,327,836,448` bytes (4.33 GB: `Qwen3-4B-Instruct-2507` `Q8_0` + 8-class routers and experts at layers 9, 18, 27) |
| sha256 | `71d62c7694ab9be37e3b053732413062fcca7f16b95d181c179c5e057038a18d` |
| Architecture | `hy_v3` with per-layer MoE at layers 9, 18, 27: 8 experts each (`none` + 7 creative routes), top-1 |

## How it was trained

1. **Clean newline-intact corpus (`49,758` creative pairs + `1,521` answered `none` controls).** Built from cleaned
   public writing corpora (`opus-writing-prompts`, `children`, `poetry` with chat preambles stripped, `worldbuilding`
   with Q&A forum chatter stripped, `nemotron` character profiles, scene-bounded `<= 4,096`-token screenplays,
   non-toxic `WildChat` scenes) plus 119 rubric-verified teacher answers, with all held-out and diagnostic prompts
   excluded (`0` overlaps).
2. **Joint expert training (`story-full-20261206`).** Frozen BF16 `Qwen3-4B-Instruct-2507`, **44,718** training pairs
   and **5,040** held-out pairs (`0` dropped at `--chunk-tokens 4096`), **2,795** AdamW steps (`batch 16`, `lr 1e-3`,
   `--weight-decay 0.01`, `6.78 s` median step, `10.42 GB` peak on one RX 9070 XT). Held-out answer cross-entropy fell
   from **2.7756** (plain Qwen) to **1.6820** at step 2,795.
3. **Unifying overlapping story routes + sequential router fit (`F-14`).** `general_story` and `story` overlapped at
   layer 9; merging them into `story` (`router.collapse_state`, keeping `story` weights: `1.7710` combined story CE vs
   `1.8890` for `general_story`) and fitting `L9 → L18 → L27` sequentially in RAM with active experts gave **87.88 %**
   three-layer agreement-and-right and **97.5–99.6 %** `none` answer accuracy.
4. **Bounding Qwen3 cubic SwiGLU norms (`F-13`).** Unlike Gemma 4 (`rms(y @ down) * w2`), Qwen3's `hy_v3` adds
   `silu(x @ gate) * (x @ up) @ down` raw, so 2,795 steps grew `||gate|| * ||up|| * ||down||` at layer 18 from ~950 to
   ~20,255 and caused 2 of 27 diagnostic prompts to loop. Projecting per-expert Frobenius norms inside
   `Steer.clamp_norms_` (`gate_cap = 14.31`, `down_cap = 8.10`) eliminated all loops (**27 / 27 stops**) with zero
   `llama.cpp` changes.

## Limits

1. **Corpus-trained rather than self-distilled.** Unlike `MoSV-Qwen3-4B` (7 general/engineering topics trained on the
   base model's own rule-guided answers via `mosv.make_answers --check`), this model trained primarily on cleaned
   external creative-writing corpora (`49,758` pairs), so its style reflects those corpora (for example, occasional
   story sign-offs or section headers on long fantasy lore stories).
2. **Diagnostic set, not a large locked judge benchmark.** The 27-prompt uncapped set was used across rounds to diagnose
   and verify loop and routing fixes (`F-13`, `F-14`); this model was not scored on a 40-prompt-per-topic locked Claude
   Haiku benchmark like `results/mosv_qwen3_4b.json`.
3. **Tested on AMD Windows only** (two RX 9070 XT GPUs, ROCm PyTorch for training, Vulkan `llama-server` and LM Studio
   for inference).
4. **English only. Research only:** not for production use.

## License

**Code, MoSV experts, routers and steering vectors: MIT.** The GGUF also contains the base model's weights, which stay
under the base model's own license: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
Apache-2.0.
