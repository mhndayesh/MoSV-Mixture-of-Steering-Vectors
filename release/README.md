# Model cards

Copies of the Hugging Face model cards. Image and file links in the cards are relative to the Hugging Face repos,
where the files are, so on GitHub a link to a file that is only on Hugging Face (the GGUF files, the `code/` folder
of `mhndayesh/mosv`) does not work.

The first three are the cards of the current-method releases: `MoSV-Qwen3-4B` and `MoSV-Gemma-4-12B` (2026-12-02, seven
topics each) and `MoSV-Qwen3-4B-Writing` (2026-12-06, seven creative-writing topics on 44,718 pairs). All are in the
[MoSV collection](https://huggingface.co/collections/mhndayesh/mosv-mixture-of-steering-vectors-models-6b0741f6d2a1ae60f85f3dbb).
MoSV-Gemma-4-12B (new: Google's QAT Q4_0 file, seven topics) is not MoSV-Gemma-4-12B-v6.0.1 (older: Q4_K_M, three
topics). MoSV-Qwen3-4B (new: `MoSV-Qwen3-4B-Q8_0.gguf`, seven topics) is not the v4 file `MoSV-Qwen3-4B-F16.gguf`
that the older repo `mhndayesh/mosv` holds: that is a different, older model.

| Card here | Hugging Face repo | What it is |
|---|---|---|
| [MoSV-Qwen3-4B/README.md](MoSV-Qwen3-4B/README.md) | [mhndayesh/MoSV-Qwen3-4B](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B) | Qwen3-4B with seven experts (debugging, explanation, performance, professional email, security, story, teaching); numbers from `results/mosv_qwen3_4b.json` |
| [MoSV-Gemma-4-12B/README.md](MoSV-Gemma-4-12B/README.md) | [mhndayesh/MoSV-Gemma-4-12B](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B) | Gemma 4 12B with the same seven experts; numbers from `results/mosv_gemma4_12b.json` |
| [MoSV-Qwen3-4B-Writing/README.md](MoSV-Qwen3-4B-Writing/README.md) | [mhndayesh/MoSV-Qwen3-4B-Writing](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Writing) | Qwen3-4B with seven creative-writing experts (`character`, `children`, `poetry`, `scifi`, `screenplay`, `story`, `worldbuilding` + `none`), trained on 44,718 pairs with norm-bounded experts (`F-13`) and sequential in-RAM router (`F-14`); numbers from `results/writing_qwen3_4b.json` |
| [MoSV-Qwen3-4B-Coder/README.md](MoSV-Qwen3-4B-Coder/README.md) | [mhndayesh/MoSV-Qwen3-4B-Coder](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Coder) | Qwen3-4B with debugging, performance and security experts |
| [MoSV-Qwen3-4B-v6.0.1/README.md](MoSV-Qwen3-4B-v6.0.1/README.md) | [mhndayesh/MoSV-Qwen3-4B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-v6.0.1) | Qwen3-4B with debugging and system-design experts |
| [MoSV-Gemma-4-12B-v6.0.1/README.md](MoSV-Gemma-4-12B-v6.0.1/README.md) | [mhndayesh/MoSV-Gemma-4-12B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B-v6.0.1) | Gemma 4 12B with teaching, debugging and story experts; its three figures are in the folder |
| [mosv_hf_README.md](mosv_hf_README.md) | [mhndayesh/mosv](https://huggingface.co/mhndayesh/mosv) | card of the older repo: v4 (one GGUF, 8 topics) and the v3 vectors and router |
