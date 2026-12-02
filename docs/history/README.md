# History

Records of earlier generations of MoSV. Each page was true when it was written and is kept for the measurements and
the reasons behind today's method. Their commands no longer run on `main`: the code they name is at git tag
`pre-cleanup-2026-12-01` (everything up to v6.0.1 on Gemma) or at commit `8de5985` (what came after it: v6.0.1 on
Qwen3-4B, the system-design branches, direct training).

To make a model with the current method, read [../QUICKSTART.md](../QUICKSTART.md).

| Page | Generation | Model | What it holds |
|---|---|---|---|
| [PROGRESS.md](PROGRESS.md) | v3 to v6.0.1 | Qwen3-4B, Bonsai-4B, Gemma 4 12B | the progress log: results 1-6, decisions by date, hardware rules |
| [V4_MOE.md](V4_MOE.md) | v4 | Qwen3-4B | the v3 steering vectors distilled into MoE experts inside one GGUF |
| [V5_BONSAI.md](V5_BONSAI.md) | v5 | Bonsai-4B (1-bit) | RL straight into the GGUF experts, one engineering expert |
| [V6_GEMMA.md](V6_GEMMA.md) | v6.0 and v6.0.1 | Gemma 4 12B | why RL gave no gain on a strong model, and the method that replaced it (gate, yes/no checks, tell, check, train) |
| [QWEN3_4B_V6_0_1.md](QWEN3_4B_V6_0_1.md) | v6.0.1 | Qwen3-4B | every locked choice and result of MoSV-Qwen3-4B v6.0.1 (debugging, system design) |
| [SYSTEM_DESIGN_BRANCHES.md](SYSTEM_DESIGN_BRANCHES.md) | after v6.0.1 | Qwen3-4B | six system-design branches, replaced on 2026-12-02 by two groups (performance, security) |
| [REFERENCE.md](REFERENCE.md) | v3 to v6.0.1 | all of the above | the recipe, the data files and fields, the data rules and the training methods of that time |
| [TRAINING_BIBLE.md](TRAINING_BIBLE.md) | v3 to v6.0.1 | all of the above | the training rules distilled from those versions, each with the measurement that decided it |

Result files these pages cite are indexed in [../../results/README.md](../../results/README.md).
