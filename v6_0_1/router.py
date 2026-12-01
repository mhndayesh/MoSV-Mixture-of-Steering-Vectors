"""The router: which expert each token goes to. One small linear layer per steer layer, fitted once before training.

In llama.cpp's gemma4 MoE layer every token picks the expert with the largest score, where
    scores = rms(h) / sqrt(width) @ router matrix          (h = the hidden state entering the feed-forward block)
Class 0 is "none": its expert is all zeros, so a token routed there passes through unchanged. That is how the
shipped model stays the plain model on everything that is not a trained topic.

Differences from v6's router (train_gate in v6/train.py):
  - the classes come from the gate: "none" plus only the topics being trained. math_solving and any skipped topic
    are labeled "none", so they keep the base behavior;
  - the texts are answers build_data.py already recorded, so nothing has to be generated here;
  - a trained topic is shown its plain answers AND its kept told answers, because after training the model's own
    words will look like the told ones.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

POSITIONS = 48      # token positions sampled from each text
ANSWER_TOKENS = 96  # answer tokens read from each text (the prompt is always read in full)
STEPS, LR = 500, 1e-2  # logistic-regression fit, the same as v6


# One router per base model, reused by every run and grown when a topic is added (owner, 2026-11-30). It reads the
# plain model's hidden states (expert strength is zero while it is fitted), so training experts never makes it stale.
# Its class list is the run's class list: a topic the router knows but the run has no kept answers for gets an
# all-zero expert, so its tokens are still told apart from the trained topics and pass through unchanged.


def plan(saved_classes: list[str] | None, topics: list[str]) -> tuple[list[str], bool]:
    """(classes for this run, must the router be fitted). Known classes keep their order; new topics go at the end."""
    if not saved_classes:
        return ["none", *topics], True
    new = [t for t in topics if t not in saved_classes]
    return [*saved_classes, *new], bool(new)


def saved_classes(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    import torch
    return torch.load(path, map_location="cpu")["classes"]


def remember(path: Path, rows: list[dict]) -> list[dict]:
    """Add these labeled texts to the model's router texts (no duplicates) and return all of them."""
    seen, kept = set(), []
    old = [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []
    for r in old + [{"label": r["label"], "prompt": r["prompt"], "answer": r["answer"]} for r in rows]:
        key = (r["label"], r["prompt"][:300], r["answer"][:300])
        if key not in seen:
            seen.add(key)
            kept.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    return kept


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
    """(prompt tokens, answer tokens) of one labeled text.

    v6.0.1 rows carry "prompt" and "answer" text; the prompt is chat-formatted exactly as at test time.
    v7 rows carry ready-made "head" and "tail" token lists (any chat, with system message or earlier turns).
    """
    from v6.train import prompt_ids

    if "head" in row:
        return row["head"], row["tail"]
    return prompt_ids(tok, [row["prompt"]])[0], tok.encode(row["answer"], add_special_tokens=False)


def collect(torch, model, steer, items: list[tuple], rng: random.Random) -> tuple:
    """Run each (class index, prompt tokens, answer tokens) text through the model; return the router inputs at
    sampled tokens.

    Returns ({layer: features}, labels, is_answer_token). Expert strength is still zero here, so these are the base
    model's hidden states.
    """
    from v6.train import text_core
    from v6_0_1.model import router_hooks

    grabbed = {}  # layer -> the router's input for the text being read (filled by the hooks below)
    hooks = router_hooks(text_core(model), steer, grabbed)
    xs, ys, in_answer = {l: [] for l in steer.layers}, [], []
    try:
        with torch.inference_mode():
            for label, head, answer in items:
                full = head + answer[:ANSWER_TOKENS]
                text_core(model)(input_ids=torch.tensor([full], device="cuda:0"), use_cache=False)
                pos = sorted(rng.sample(range(len(full)), min(POSITIONS, len(full))))
                for l in steer.layers:  # already scaled the way llama.cpp scales it before the router matrix
                    xs[l].append(grabbed[l][pos].half().cpu())
                ys += [label] * len(pos)
                in_answer += [p >= len(head) for p in pos]
    finally:
        for h in hooks:
            h.remove()
    return {l: torch.cat(v) for l, v in xs.items()}, torch.tensor(ys), torch.tensor(in_answer)


def fit(torch, model, tok, steer, rows: list[dict], per_class: int, seed: int) -> dict:
    """Fit steer.gate from labeled texts ({"label", "prompt", "answer"}); returns held-out accuracy per layer.

    One text in six of every class is held out and never used for fitting; accuracy is measured on those.
    """
    rng = random.Random(seed)
    parts = {"fit": [], "check": []}
    for index, name in enumerate(steer.classes):
        texts = [r for r in rows if r["label"] == name]
        if not texts:
            raise SystemExit(f"router: no texts for class '{name}' (run build_data first)")
        rng.shuffle(texts)
        texts = texts[:per_class]
        cut = max(1, len(texts) // 6)
        parts["check"] += [(index, *tokens(tok, r)) for r in texts[:cut]]
        parts["fit"] += [(index, *tokens(tok, r)) for r in texts[cut:]]
    data = {part: collect(torch, model, steer, items, rng) for part, items in parts.items()}

    n, accuracy = len(steer.classes), {}
    for l in steer.layers:
        x, y = data["fit"][0][l].cuda().float(), data["fit"][1].cuda()
        w = torch.zeros(n, steer.width, device="cuda", requires_grad=True)
        weight = (len(y) / (n * torch.bincount(y, minlength=n).clamp_min(1))).float()  # every class counts the same
        opt = torch.optim.Adam([w], lr=LR)
        for _ in range(STEPS):
            loss = torch.nn.functional.cross_entropy(x @ w.T, y, weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        steer.gate[l].copy_(w.detach().cpu())  # through the CPU: the layer may be on another card (two_cards.py); this matrix is written into the GGUF as the layer's router
        xc, yc, ac = data["check"][0][l].cuda().float(), data["check"][1], data["check"][2]
        pred = (xc @ w.detach().T).argmax(-1).cpu()
        accuracy[l] = {"all": round(float((pred == yc).float().mean()), 4),                      # every sampled token
                       "answer_tokens": round(float((pred[ac] == yc[ac]).float().mean()), 4),    # tokens of the answer only
                       "none_kept_none": round(float((pred[yc == 0] == 0).float().mean()), 4)}   # "leave alone" tokens left alone
    return {"texts": {part: len(items) for part, items in parts.items()}, "held_out_accuracy": accuracy}
