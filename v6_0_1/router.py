"""The router: which expert each token goes to. One small linear layer per steer layer.

Step 1 of every training run (owner, 2026-12-02): it is fitted on the run's own data before the experts train, and
checked on the held-out prompts, which neither the router nor the experts ever see. Class 0 is "none": its expert is
all zeros, so a token routed there passes through unchanged. That is how the model stays the plain model on
everything that is not a trained topic.

It reads tokens from the prompt and the WHOLE answer. Reading only the first 96 answer tokens (until 2026-12-02) got
95-97 % of unseen none / debugging / system-design tokens right; the whole answer gets over 99 %. With --router-data
it also learns from thousands of labeled prompts (docs/ROUTER_PIPELINE.md).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

from v6_0_1.core import prompt_ids, text_core

POSITIONS = {False: 16, True: 128}  # token positions sampled from a text without / with an answer
MAX_TOKENS, BATCH_TOKENS = 4096, 12000  # longest text read; texts x longest text in one forward pass
EPOCHS, MIN_STEPS, STEP_TOKENS, LR, L2 = 12, 600, 8192, 3e-3, 1e-4


def saved_classes(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    import torch
    return torch.load(path, map_location="cpu")["classes"]


def everyday_texts(*paths: Path, topics: list[str]) -> list[dict]:
    """Texts that belong to no topic of this run (class "none"), from the first of `paths` that exists."""
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        raise SystemExit(f"router: no everyday texts for class 'none' (looked in {', '.join(map(str, paths))})")
    rows = [{"label": "none", **json.loads(line)} for line in path.open(encoding="utf-8") if line.strip()]
    return [{**r, "id": hashlib.sha256(r["prompt"].encode()).hexdigest()[:16]} for r in rows
            if r["label"] == "none" and r["label"] not in topics]


def save(torch, path: Path, steer, model_name: str, report: dict) -> None:
    torch.save({"classes": list(steer.classes), "layers": list(steer.layers), "model": model_name, "report": report,
                "gate": {l: steer.gate[l].detach().cpu() for l in steer.layers}}, path)


def load_into(torch, path: Path, steer, model_name: str) -> dict:
    s = torch.load(path, map_location="cpu")
    if s["model"] != model_name or list(s["layers"]) != list(steer.layers) or s["classes"] != list(steer.classes):
        raise SystemExit(f"{path} was fitted for {s['model']} {s['classes']} at layers {s['layers']}: refit it")
    for l in steer.layers:
        steer.gate[l].copy_(s["gate"][l])
    return s["report"]


def tokens(tok, row: dict) -> tuple[list[int], list[int]]:
    """(prompt tokens, answer tokens) of one labeled text; the prompt is chat-formatted exactly as at test time."""
    return prompt_ids(tok, [row["prompt"]])[0], tok.encode(row.get("answer") or "", add_special_tokens=False)


class Done(Exception):
    """Raised by a hook once the last needed layer has run: the rest of the forward pass is not needed."""


def collect(torch, model, steer, items: list[tuple], rng: random.Random) -> tuple:
    """Run the (class index, prompt tokens, answer tokens) texts through the model in batches; return the router inputs
    at sampled tokens: ({layer: features}, labels, is_answer_token).

    Expert strength is still zero here, so these are the base model's hidden states.
    """
    from v6_0_1.model import router_hooks

    def stop(*_):
        raise Done

    core, grabbed = text_core(model), {}
    hooks = [*router_hooks(core, steer, grabbed), core.layers[max(steer.layers) + 1].register_forward_pre_hook(stop)]
    xs, ys, in_answer = {l: [] for l in steer.layers}, [], []
    texts = sorted(((label, len(head), (head + answer)[:MAX_TOKENS]) for label, head, answer in items), key=lambda t: len(t[2]))
    try:
        for batch in batches(texts):
            width = max(len(full) for _, _, full in batch)
            ids = torch.zeros(len(batch), width, dtype=torch.long)
            mask = torch.zeros(len(batch), width, dtype=torch.long)
            for j, (_, _, full) in enumerate(batch):
                ids[j, :len(full)], mask[j, :len(full)] = torch.tensor(full), 1
            with torch.inference_mode():
                try:
                    core(input_ids=ids.to("cuda:0"), attention_mask=mask.to("cuda:0"), use_cache=False)
                except Done:
                    pass
            for j, (label, head, full) in enumerate(batch):
                pos = sorted(rng.sample(range(len(full)), min(POSITIONS[len(full) > head], len(full))))
                for l in steer.layers:  # already scaled the way llama.cpp scales it before the router matrix
                    xs[l].append(grabbed[l][j, pos].half().cpu())
                ys += [label] * len(pos)
                in_answer += [p >= head for p in pos]
    finally:
        for h in hooks:
            h.remove()
    return {l: torch.cat(v) for l, v in xs.items()}, torch.tensor(ys), torch.tensor(in_answer)


def batches(texts: list[tuple]):
    """Groups of texts (sorted by length) whose padded size stays under BATCH_TOKENS."""
    part = []
    for text in texts:
        if part and len(text[2]) * (len(part) + 1) > BATCH_TOKENS:
            yield part
            part = []
        part.append(text)
    if part:
        yield part


def fit(torch, model, tok, steer, rows: list[dict], held: list[dict], seed: int) -> dict:
    """Fit steer.gate from labeled texts ({"label", "prompt", "answer" (may be missing)}); returns its accuracy on
    `held`, per layer. Nothing is cut to equal sizes: every class counts the same in the loss."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if missing := set(steer.classes) - {r["label"] for r in rows}:
        raise SystemExit(f"router: no texts for {sorted(missing)}")
    item = lambda r: (steer.classes.index(r["label"]), *tokens(tok, r))  # noqa: E731
    xs, y, _ = collect(torch, model, steer, [item(r) for r in rows], rng)
    xc, yc, in_answer = collect(torch, model, steer, [item(r) for r in held], rng)

    n, y, accuracy = len(steer.classes), y.cuda(), {}
    weight = (len(y) / (n * torch.bincount(y, minlength=n).clamp_min(1))).float()  # every class counts the same
    steps = math.ceil(len(y) / STEP_TOKENS)
    for l in steer.layers:
        x = xs.pop(l).cuda()
        w = torch.zeros(n, steer.width, device="cuda", requires_grad=True)
        opt = torch.optim.Adam([w], lr=LR)
        for _ in range(max(EPOCHS, math.ceil(MIN_STEPS / steps))):
            order = torch.randperm(len(y), device="cuda")
            for part in order.split(STEP_TOKENS):
                loss = torch.nn.functional.cross_entropy(x[part].float() @ w.T, y[part], weight=weight) + L2 * (w ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
        steer.gate[l].copy_(w.detach().cpu())  # through the CPU: the layer may be on another card (two_cards.py); this matrix is written into the GGUF as the layer's router
        accuracy[l] = report(steer.classes, (xc[l].cuda().float() @ w.detach().T).argmax(-1).cpu(), yc, in_answer)
        del x
    return {"texts": {"fit": len(rows), "held_out": len(held)}, "held_out_accuracy": accuracy}


def report(classes: list[str], picked, wanted, in_answer) -> dict:
    """Share of held-out tokens sent to the right expert, per class: in prompts and in answers (None = no such text)."""
    share = lambda keep: round(float((picked[keep] == wanted[keep]).float().mean()), 4) if bool(keep.any()) else None  # noqa: E731
    return {part: {name: share(inside & (wanted == k)) for k, name in enumerate(classes)}
            for part, inside in (("prompt", ~in_answer), ("answer", in_answer))}
