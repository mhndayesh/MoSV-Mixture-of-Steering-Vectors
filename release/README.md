# Model cards

Copies of the Hugging Face model cards, and two drafts. Image and file links in the published cards are relative to
the Hugging Face repos, where the files are, so on GitHub a link to a file that is only on Hugging Face (the GGUF
files, the `code/` folder of `mhndayesh/mosv`) does not work.

The two drafts are the cards of the current models (trained and tested 2026-12-02). Those models are **not
published**: there is no Hugging Face repo and no GGUF to download. Their links point into this repo.

| Card here | Hugging Face repo | What it is |
|---|---|---|
| [MoSV-Qwen3-4B-7-topics/README.md](MoSV-Qwen3-4B-7-topics/README.md) | none: **draft, not published** | Qwen3-4B with seven experts (debugging, explanation, performance, professional email, security, story, teaching); numbers from `results/mosv_qwen3_4b.json` |
| [MoSV-Gemma-4-12B-7-topics/README.md](MoSV-Gemma-4-12B-7-topics/README.md) | none: **draft, not published** | Gemma 4 12B with the same seven experts; numbers from `results/mosv_gemma4_12b.json` |
| [MoSV-Qwen3-4B-Coder/README.md](MoSV-Qwen3-4B-Coder/README.md) | [mhndayesh/MoSV-Qwen3-4B-Coder](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-Coder) | Qwen3-4B with debugging, performance and security experts |
| [MoSV-Qwen3-4B-v6.0.1/README.md](MoSV-Qwen3-4B-v6.0.1/README.md) | [mhndayesh/MoSV-Qwen3-4B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Qwen3-4B-v6.0.1) | Qwen3-4B with debugging and system-design experts |
| [MoSV-Gemma-4-12B-v6.0.1/README.md](MoSV-Gemma-4-12B-v6.0.1/README.md) | [mhndayesh/MoSV-Gemma-4-12B-v6.0.1](https://huggingface.co/mhndayesh/MoSV-Gemma-4-12B-v6.0.1) | Gemma 4 12B with teaching, debugging and story experts; its three figures are in the folder |
| [mosv_hf_README.md](mosv_hf_README.md) | [mhndayesh/mosv](https://huggingface.co/mhndayesh/mosv) | card of the older repo: v4 (one GGUF, 8 topics) and the v3 vectors and router |
