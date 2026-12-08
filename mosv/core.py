"""The small pieces the trainer, the router and the tests share: the log, the output layer, the backward pass.

policy_backward and build_policy_batch are named after policy-gradient training. The trainer calls them with every
weight ("advantage") set to 1, which makes the loss plain cross-entropy on the answer tokens (train.teach).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from mosv.config import CONFIG, path

HEAD_CHUNK = 512  # positions sent through the output layer (262k words on Gemma) at a time: keeps memory flat


def use_gguf_py() -> None:
    """Make the gguf package importable: the folder named in mosv.toml, or the installed one (pip install gguf)."""
    if CONFIG.get("tools", {}).get("gguf_py"):
        sys.path.insert(0, str(path("tools", "gguf_py", "")))


def recommended_sampling(hf: Path) -> dict:
    """The model's own generation_config, with every other llama.cpp sampler written out as off.

    Written out because llama.cpp turns some samplers on by itself (min_p 0.05) when a request leaves them out."""
    g = json.loads((hf / "generation_config.json").read_text(encoding="utf-8"))
    if not g.get("do_sample") or "temperature" not in g:
        # Base (non-instruct) checkpoints ship greedy configs with no sampler values. Falling back to temperature 1.0,
        # top_k 0, top_p 1.0 samples the raw distribution and produces word salad (2026-12-08: every Qwen3-4B-Base run).
        g = {"temperature": 0.7, "top_k": 20, "top_p": 0.8}
    return {"temperature": float(g.get("temperature", 1.0)), "top_k": int(g.get("top_k", 0)),
            "top_p": float(g.get("top_p", 1.0)), "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "top_n_sigma": -1, "xtc_probability": 0.0,
            "dry_multiplier": 0.0}


class Log:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, **row) -> None:
        row = {"time": round(time.time(), 1), **row}
        with (self.folder / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if name == "log.jsonl":
            print(json.dumps(row, ensure_ascii=False)[:600], flush=True)


def prompt_ids(tok, texts: list[str]) -> list[list[int]]:
    chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for t in texts]
    return [tok.encode(c, add_special_tokens=False) for c in chats]


def text_core(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def logits(model, hidden, softcap: float):
    import torch

    out = model.lm_head(hidden).float()
    return torch.tanh(out / softcap) * softcap if softcap else out


def policy_backward(model, softcap, batch, advantages, norm, head_chunk: int = HEAD_CHUNK) -> float:
    import torch

    hidden = text_core(model)(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                              use_cache=False).last_hidden_state
    selected = hidden[batch["rows"], batch["cols"]]
    proxy = selected.detach().requires_grad_(True)
    weights = advantages.to(proxy.device, torch.float32)[batch["owners"]] / norm
    total = 0.0
    for start in range(0, proxy.shape[0], head_chunk):
        idx = torch.arange(start, min(start + head_chunk, proxy.shape[0]), device=proxy.device)
        lp = torch.log_softmax(logits(model, proxy[idx], softcap), dim=-1)
        loss = -(weights[idx] * lp.gather(1, batch["targets"][idx].unsqueeze(1)).squeeze(1)).sum()
        loss.backward()
        total += float(loss.detach())
    # A batch whose tokens all route to "none" has no active expert gradient.
    if selected.requires_grad:
        selected.backward(proxy.grad)
    return total


def token_chunks(indices: list[int], lengths: list[int], budget: int) -> list[list[int]]:
    """Group answers so rows x longest answer stays under the gradient memory budget."""
    chunks, current, longest = [], [], 0
    for index in sorted(indices, key=lambda i: lengths[i]):
        width = max(longest, lengths[index])
        if current and width * (len(current) + 1) > budget:
            chunks.append(current)
            current, width = [], lengths[index]
        current.append(index)
        longest = width
    return chunks + ([current] if current else [])


def build_policy_batch(torch, prompts: list[list[int]], completions: list[list[int]], pad_id: int, device) -> dict:
    """Each hidden position predicts the next token, so scoring starts at the prompt's last token."""
    inputs = [prompt + completion[:-1] for prompt, completion in zip(prompts, completions)]
    width = max(len(row) for row in inputs)
    ids = torch.full((len(inputs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(inputs), width), dtype=torch.long)
    rows, cols, targets, owners = [], [], [], []
    for index, (row, prompt, completion) in enumerate(zip(inputs, prompts, completions)):
        ids[index, :len(row)] = torch.tensor(row, dtype=torch.long)
        mask[index, :len(row)] = 1
        for offset, token in enumerate(completion):
            rows.append(index)
            cols.append(len(prompt) - 1 + offset)
            targets.append(token)
            owners.append(index)
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device),
            "rows": torch.tensor(rows, device=device), "cols": torch.tensor(cols, device=device),
            "targets": torch.tensor(targets, device=device), "owners": torch.tensor(owners, device=device)}
