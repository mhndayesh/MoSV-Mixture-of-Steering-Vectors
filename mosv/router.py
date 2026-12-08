"""The router: which expert each token goes to. One small linear layer per steer layer.

Step 1 of a training run (unless --reuse-router takes a saved one): it is fitted on the run's own data before the
experts train, and checked on the held-out prompts, which neither the router nor the experts ever see. Step 3
(--tune-router) fits the later layers again while the trained experts act. Class 0 is "none": its expert is all zeros, so a
token routed there passes through unchanged. Tokens the router sends there are how the model stays close to the plain
model outside its topics; the router is not perfect, so some of those tokens do reach an expert.

It reads tokens from the prompt and the WHOLE answer. Reading only the first 96 answer tokens got 95-97 % of held-out
none / debugging / system-design tokens right; the whole answer gets over 99 %. With --router-data it also learns
from thousands of labeled prompts (docs/ROUTER_PIPELINE.md).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from mosv.core import prompt_ids, text_core

QUOTE_SPAN_RE = re.compile(r'(?:“[^”\n]{2,400}”|"[^"\n]{2,400}")')

POSITIONS = {False: 16, True: 128}  # token positions sampled from a text without / with an answer
SHARD_BYTES = 2_500_000_000  # the hidden states go to disk in pieces of this size; with one piece being written or read
                             # ahead, RAM holds at most two: 5 GB however much data there is
MAX_TOKENS = int(os.environ.get("MOSV_ROUTER_MAX_TOKENS", "4096"))
BATCH_TOKENS = int(os.environ.get("MOSV_ROUTER_BATCH_TOKENS", "12000"))  # longest text read; texts x longest text in one forward pass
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
        raise SystemExit("router: no everyday texts for class 'none': pass --none FILE (or --router-data FOLDER). "
                         f"Not found: {', '.join(map(str, paths))}")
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


def tokenize_rows(tok, rows: list[dict], classes) -> list[tuple]:
    """Tokenize in input order with a bounded queue when workers are enabled.

    Rows may optionally set `dialogue_spans=True` (labels answer tokens inside quotation marks as `'dialogue'`)
    and `answer_only=True` (samples only answer tokens when the prompt does not specify POV).
    """
    workers = int(os.environ.get("MOSV_ROUTER_TOKEN_WORKERS", "1"))
    if workers < 1:
        raise ValueError("MOSV_ROUTER_TOKEN_WORKERS must be positive")
    indices = {label: index for index, label in enumerate(classes)}
    dial_idx = indices.get("dialogue")

    def encode(row):
        base_idx = indices[row["label"]]
        p_ids = prompt_ids(tok, [row["prompt"]])[0]
        ans = row.get("answer") or ""
        if row.get("dialogue_spans") and dial_idx is not None and ans:
            enc = tok(ans, add_special_tokens=False, return_offsets_mapping=True)
            a_ids = list(enc["input_ids"])
            offs = enc["offset_mapping"]
            dmask = np.zeros(len(ans), dtype=bool)
            for m in QUOTE_SPAN_RE.finditer(ans):
                dmask[m.start():m.end()] = True
            ans_lbls = [
                (dial_idx if ((a + b) // 2 < len(dmask) and dmask[(a + b) // 2]) else base_idx)
                for (a, b) in offs
            ]
            return base_idx, p_ids, a_ids, ans_lbls, bool(row.get("answer_only", False))
        a_ids = tok.encode(ans, add_special_tokens=False)
        if row.get("answer_only"):
            return base_idx, p_ids, a_ids, None, True
        return base_idx, p_ids, a_ids

    if workers == 1:
        return [encode(row) for row in rows]
    items = []
    pending = iter(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while block := list(islice(pending, 256)):
            items.extend(pool.map(encode, block))
    return items


def same_card(index, like):
    """`index` on the card of `like`. From another card it goes through the CPU, as every hand-off does (two_cards.py)."""
    return index if index.device == like.device else index.to("cpu").to(like.device)


class Done(Exception):
    """Raised by a hook once the last needed layer has run: the rest of the forward pass is not needed."""


class Store:
    """Hidden states on disk, in pieces of SHARD_BYTES: x_<layer>.npy (float16), y.npy (class), answer.npy, per piece.

    add() fills a RAM buffer; a full buffer is written by a helper thread while reading goes on. pieces() reads them back,
    the next one loaded while the current one is used. So RAM holds at most two pieces.
    """

    def __init__(self, folder: Path, layers):
        self.folder, self.layers, self.count, self.labels = folder, tuple(layers), 0, []
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        self.buffer, self.size, self.writer = self.empty(), 0, None

    def empty(self) -> dict:
        return {"x": {l: [] for l in self.layers}, "y": [], "answer": []}

    def add(self, xs: dict, y: list[int], answer: list[bool]) -> None:
        for l in self.layers:
            self.buffer["x"][l].append(xs[l])
        self.buffer["y"] += y
        self.buffer["answer"] += answer
        self.size += sum(xs[l].nbytes for l in self.layers)
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.buffer["y"]:
            return
        if self.writer:
            self.writer.join()  # one piece in flight at most
        full, self.buffer, self.size = self.buffer, self.empty(), 0
        place = self.folder / f"{self.count:04d}"
        self.count += 1
        self.labels += full["y"]
        self.writer = threading.Thread(target=self.write, args=(full, place))
        self.writer.start()

    def write(self, piece: dict, place: Path) -> None:
        place.mkdir()
        for l in self.layers:
            np.save(place / f"x_{l}.npy", np.concatenate(piece["x"][l]))
        np.save(place / "y.npy", np.asarray(piece["y"], np.int64))
        np.save(place / "answer.npy", np.asarray(piece["answer"], bool))

    def close(self) -> None:
        self.flush()
        if self.writer:
            self.writer.join()

    def pieces(self, order: list[int] | None = None):
        """Yield ({layer: x}, y, answer) per piece, reading the next one ahead in a helper thread."""
        order = list(range(self.count)) if order is None else order
        load = lambda k: ({l: np.load(self.folder / f"{k:04d}" / f"x_{l}.npy") for l in self.layers},  # noqa: E731
                          np.load(self.folder / f"{k:04d}" / "y.npy"), np.load(self.folder / f"{k:04d}" / "answer.npy"))
        ahead = {}
        def fetch(k):
            ahead[k] = load(k)
        thread = threading.Thread(target=fetch, args=(order[0],)) if order else None
        if thread:
            thread.start()
        for n, k in enumerate(order):
            thread.join()
            piece = ahead.pop(k)
            if n + 1 < len(order):
                thread = threading.Thread(target=fetch, args=(order[n + 1],))
                thread.start()
            yield piece

    def label_regions(self):
        for k in range(self.count):
            yield (np.load(self.folder / f"{k:04d}" / "y.npy"),
                   np.load(self.folder / f"{k:04d}" / "answer.npy").astype(np.int64))

    def remove(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    @classmethod
    def reopen(cls, folder: Path, layers) -> "Store":
        """The finished pieces already in `folder`, to read them again (nothing is deleted)."""
        store = cls.__new__(cls)
        store.folder, store.layers, store.writer = folder, tuple(layers), None
        store.count = len([p for p in folder.iterdir() if p.is_dir()])
        store.labels = [int(v) for k in range(store.count) for v in np.load(folder / f"{k:04d}" / "y.npy")]
        store.buffer, store.size = store.empty(), 0
        return store

    def unit_scale(self, layer: int, rows: int = 20000) -> float:
        """What to multiply this layer's stored inputs by so that their numbers have size 1 (root mean square), from
        the first rows of the first piece."""
        x = np.load(self.folder / "0000" / f"x_{layer}.npy", mmap_mode="r")[:rows].astype(np.float32)
        return float(1 / max(np.sqrt((x ** 2).mean()), 1e-12))


class MemStore:
    """In-RAM counterpart of Store: holds sampled FP16 router activations in memory with zero disk I/O."""

    def __init__(self, layers):
        self.layers, self.count, self.labels = tuple(layers), 0, []
        self._pieces: list[tuple[dict, np.ndarray, np.ndarray]] = []
        self.buffer, self.size = self.empty(), 0

    def empty(self) -> dict:
        return {"x": {l: [] for l in self.layers}, "y": [], "answer": []}

    def add(self, xs: dict, y: list[int], answer: list[bool]) -> None:
        for l in self.layers:
            self.buffer["x"][l].append(xs[l])
        self.buffer["y"] += y
        self.buffer["answer"] += answer
        self.size += sum(xs[l].nbytes for l in self.layers)
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.buffer["y"]:
            return
        full, self.buffer, self.size = self.buffer, self.empty(), 0
        self._pieces.append((
            {l: np.concatenate(full["x"][l]) for l in self.layers},
            np.asarray(full["y"], np.int64),
            np.asarray(full["answer"], bool),
        ))
        self.count = len(self._pieces)
        self.labels += full["y"]

    def close(self) -> None:
        self.flush()

    def pieces(self, order: list[int] | None = None):
        order = list(range(self.count)) if order is None else order
        for k in order:
            xs, y, ans = self._pieces[k]
            yield dict(xs), y, ans

    def label_regions(self):
        for _, y, ans in self._pieces:
            yield y, ans.astype(np.int64)

    def unit_scale(self, layer: int, rows: int = 20000) -> float:
        x = self._pieces[0][0][layer][:rows].astype(np.float32)
        return float(1 / max(np.sqrt((x ** 2).mean()), 1e-12))

    def remove(self) -> None:
        self._pieces.clear()
        self.count = 0


def stratify_rows(rows: list[dict], per_class: int, seed: int = 0) -> list[dict]:
    """Cap each class at `per_class` rows, prioritizing answered rows so answer-token routing stays supervised."""
    if per_class <= 0:
        return list(rows)
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    out = []
    for label in sorted(by_label):
        group = by_label[label]
        answered = [r for r in group if (r.get("answer") or "").strip()]
        prompt_only = [r for r in group if not (r.get("answer") or "").strip()]
        rng.shuffle(answered)
        rng.shuffle(prompt_only)
        out.extend((answered + prompt_only)[:per_class])
    rng.shuffle(out)
    return out


def collapse_state(state: dict, *, drop_class: str, into_class: str, take_slot: str) -> dict:
    """Merge `drop_class` into `into_class` in a saved Steer state, placing `take_slot`'s expert weights into `into_class`."""
    import torch

    old_classes = list(state["classes"])
    if drop_class not in old_classes or into_class not in old_classes or drop_class == "none" or into_class == "none":
        raise ValueError(f"Cannot collapse {drop_class!r} into {into_class!r} in {old_classes}")
    if take_slot not in (drop_class, into_class):
        raise ValueError(f"take_slot must be {drop_class!r} or {into_class!r}")
    new_classes = [c for c in old_classes if c != drop_class]
    donor_idx = old_classes.index(take_slot) - 1
    keep_expert_indices = [
        (donor_idx if c == into_class else old_classes.index(c) - 1)
        for c in new_classes[1:]
    ]
    keep_gate_indices = [old_classes.index(c) for c in new_classes]
    idx_e = torch.tensor(keep_expert_indices, dtype=torch.long)
    idx_g = torch.tensor(keep_gate_indices, dtype=torch.long)
    new_gate = {l: g.index_select(0, idx_g).clone() for l, g in state["gate"].items()}
    new_experts = {}
    for l, parts in state["experts"].items():
        new_experts[l] = {
            k: (v.index_select(0, idx_e).clone() if v.ndim >= 2 and v.shape[0] == len(old_classes) - 1 else v.clone())
            for k, v in parts.items()
        }
    return {
        "classes": new_classes,
        "ff": state["ff"],
        "layers": list(state["layers"]),
        "gate": new_gate,
        "experts": new_experts,
    }


def collect(torch, model, steer, items: list[tuple], rng: random.Random, store: Store) -> None:
    """Run the (class index, prompt tokens, answer tokens) texts through the model in batches; put the router inputs of
    the store's layers, at sampled tokens, into `store`. Before the experts are trained their strength is zero, so
    these are the base model's hidden states. With trained experts in `steer` they act as they will when the model
    runs (each layer's router picks), so a later layer's states are the ones its router will really see."""
    from mosv.model import router_hooks

    def stop(*_):
        raise Done

    core, grabbed, last = text_core(model), {}, max(store.layers)
    hooks = [*router_hooks(core, steer, grabbed),
             *([core.layers[last + 1].register_forward_pre_hook(stop)] if last + 1 < len(core.layers) else [])]
    def _unpack_item(it):
        if len(it) == 3:
            label, head, answer = it
            return label, len(head), (head + answer)[:MAX_TOKENS], None, False
        label, head, answer, ans_lbls, ans_only = it
        full = (head + answer)[:MAX_TOKENS]
        if ans_lbls is not None:
            ans_lbls = ans_lbls[:max(0, len(full) - len(head))]
        return label, len(head), full, ans_lbls, ans_only

    texts = sorted((_unpack_item(it) for it in items), key=lambda t: len(t[2]))
    try:
        for batch in mixed_batches(texts, rng):
            width = max(len(full) for _, _, full, _, _ in batch)
            ids = torch.zeros(len(batch), width, dtype=torch.long)
            mask = torch.zeros(len(batch), width, dtype=torch.long)
            for j, (_, _, full, _, _) in enumerate(batch):
                ids[j, :len(full)], mask[j, :len(full)] = torch.tensor(full), 1
            with torch.inference_mode():
                try:
                    core(input_ids=ids.to("cuda:0"), attention_mask=mask.to("cuda:0"), use_cache=False)
                except Done:
                    pass
            picks = []
            for _, head, full, ans_lbls, ans_only in batch:
                if ans_only and len(full) > head:
                    cand = list(range(head, len(full)))
                elif ans_lbls is not None and head >= 8:
                    cand = list(range(3, max(4, head - 5))) + list(range(head, len(full)))
                else:
                    cand = list(range(len(full)))
                picks.append(sorted(rng.sample(cand, min(POSITIONS[len(full) > head], len(cand)))))
            rows = torch.tensor([j for j, pos in enumerate(picks) for _ in pos], device="cuda:0")
            cols = torch.tensor([p for pos in picks for p in pos], device="cuda:0")
            # grabbed[l] is on its layer's card (--cards 2 puts some layers on the second one); already scaled as llama.cpp scales it
            tok_labels = [
                (ans_lbls[p - head] if (ans_lbls is not None and p >= head and (p - head) < len(ans_lbls)) else label)
                for (label, head, _, ans_lbls, _), pos in zip(batch, picks)
                for p in pos
            ]
            store.add({l: grabbed[l][same_card(rows, grabbed[l]), same_card(cols, grabbed[l])].half().cpu().numpy() for l in store.layers},
                      tok_labels,
                      [p >= head for (_, head, _, _, _), pos in zip(batch, picks) for p in pos])
    finally:
        for h in hooks:
            h.remove()
    store.close()


def mixed_batches(texts: list[tuple], rng: random.Random) -> list[list[tuple]]:
    """The batches of `texts`, in random order. Like-length texts share a batch (a fast forward pass), but the batches
    must reach the disk mixed: fitting reads the pieces one after another, and a piece holding one kind of text makes the
    router forget the others (measured on Gemma 4 12B with sorted pieces: 0.4-79 % per class at the first layer)."""
    order = list(batches(texts))
    rng.shuffle(order)
    return order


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


def fit(torch, model, tok, steer, rows: list[dict], held: list[dict], seed: int, cache: Path, layers=None,
        keep_better: bool = False, in_ram: bool = False, unit_norm: bool = False) -> dict:
    """Fit steer.gate from labeled texts ({"label", "prompt", "answer" (may be missing)}); returns its accuracy on
    `held`, per layer. Prompt tokens and answer tokens get separate inverse-frequency class weights in the loss (F-14).
    The hidden states pass through `cache` on disk (Store) or `MemStore` when `in_ram=True`, so memory stays bounded.

    layers = only these layers are read and fitted (default: all). The router tune fits one layer at a time, each on
    the states that the already-tuned layers before it produce. keep_better = a layer keeps the router it had when
    that one routes the held-out texts better (mean over classes), so a tune can not make a layer worse."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    present_labels = {r["label"] for r in rows} | ({"dialogue"} if any(r.get("dialogue_spans") for r in rows) else set())
    if missing := set(steer.classes) - present_labels:
        raise SystemExit(f"router: no texts for {sorted(missing)}")
    layers = tuple(layers or steer.layers)
    if in_ram:
        train, check = MemStore(layers), MemStore(layers)
    else:
        need = (sum(POSITIONS[bool(r.get("answer"))] for r in rows + held) * steer.width * 2 * len(layers))
        if shutil.disk_usage(cache.parent if cache.parent.exists() else Path.cwd()).free < need * 1.2:
            raise SystemExit(f"router: about {need / 1e9:.0f} GB of free disk needed for the hidden states in {cache}")
        train, check = Store(cache / "train", layers), Store(cache / "held", layers)
    collect(torch, model, steer, tokenize_rows(tok, rows, steer.classes), rng, train)
    collect(torch, model, steer, tokenize_rows(tok, held, steer.classes), rng, check)
    return {"texts": {"fit": len(rows), "held_out": len(held)},
            **fit_pieces(torch, steer, train, check, rng, keep_better, unit_norm=unit_norm)}


def fit_sequential_in_ram(torch, model, tok, steer, rows: list[dict], held: list[dict], seed: int = 0) -> dict:
    """Fit every steer layer sequentially in RAM with trained experts active: L9 first, then L18 seeing L9's active
    experts, then L27 seeing L9+L18's active experts. Needs no disk cache and no separate --tune-router afterwards."""
    if missing := set(steer.classes) - {r["label"] for r in rows}:
        raise SystemExit(f"router: no texts for {sorted(missing)}")
    tok_train = tokenize_rows(tok, rows, steer.classes)
    tok_held = tokenize_rows(tok, held, steer.classes)
    acc_all = {}
    sampled_total = 0
    epochs_used = 0
    for layer in steer.layers:
        rng = random.Random(seed + layer)
        torch.manual_seed(seed + layer)
        tr, ch = MemStore((layer,)), MemStore((layer,))
        collect(torch, model, steer, tok_train, rng, tr)
        collect(torch, model, steer, tok_held, rng, ch)
        res = fit_pieces(torch, steer, tr, ch, rng, keep_better=False)
        acc_all[layer] = res["held_out_accuracy"][layer]
        sampled_total = res["sampled_tokens"]
        epochs_used = res["epochs"]
    # Final multi-layer agreement check in RAM with all fitted gates & experts active
    check = MemStore(steer.layers)
    collect(torch, model, steer, tok_held, random.Random(seed), check)
    picked, wanted, in_answer = {l: [] for l in steer.layers}, [], []
    with torch.no_grad():
        for xs, y, answer in check.pieces():
            for l in steer.layers:
                picked[l].append(routed(torch, xs[l], steer.gate[l].float().cpu().cuda()))
            wanted.append(torch.from_numpy(y))
            in_answer.append(torch.from_numpy(answer))
    check.remove()
    torch.cuda.empty_cache()
    picked = {l: torch.cat(v) for l, v in picked.items()}
    wanted, in_answer = torch.cat(wanted), torch.cat(in_answer)
    return {
        "texts": {"fit": len(rows), "held_out": len(held)},
        "sampled_tokens": sampled_total,
        "epochs": epochs_used,
        "held_out_accuracy": {l: report(steer.classes, picked[l], wanted, in_answer) for l in steer.layers},
        **agreement(torch, list(picked.values()), wanted),
    }


def fit_pieces(torch, steer, train: Store | MemStore, check: Store | MemStore, rng: random.Random,
               keep_better: bool = False, unit_norm: bool = False) -> dict:
    """The fit itself, from the pieces on disk or in RAM: no model needed. A fit whose process died after the texts were read
    can be finished from its cache with Store.reopen."""
    use_unit = unit_norm or os.environ.get("MOSV_ROUTER_UNIT_NORM") == "1"
    n, layers = len(steer.classes), train.layers
    # Balance classes separately for prompt tokens and answer tokens so prompt-only classes (e.g. none)
    # and answer-heavy classes do not bias each other across the chat-template boundary.
    counts_region = np.zeros((2, n), dtype=np.int64)
    for yk, ak in train.label_regions():
        np.add.at(counts_region, (ak, yk), 1)
    weights_region = np.ones((2, n), dtype=np.float32)
    for r in (0, 1):
        present = counts_region[r] > 0
        if present.any():
            raw_w = counts_region[r].sum() / (present.sum() * counts_region[r, present])
            # Square-root damping under unit_norm prevents lower-count spans from biasing argmax priors on borderline tokens
            weights_region[r, present] = np.sqrt(raw_w) if use_unit else raw_w
    w_table = torch.from_numpy(weights_region).cuda()
    scale = {l: (1.0 if use_unit else train.unit_scale(l)) for l in layers}
    w = {l: torch.zeros(n, steer.width, device="cuda", requires_grad=True) for l in layers}
    if use_unit:
        epochs = max(20, EPOCHS)
        steps_per_ep = max(1, math.ceil(len(train.labels) / STEP_TOKENS))
        opt = {l: torch.optim.AdamW([w[l]], lr=8e-3, weight_decay=1e-2) for l in layers}
        sched = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt[l], T_max=epochs * steps_per_ep, eta_min=2e-4)
                 for l in layers}
    else:
        epochs = max(EPOCHS, math.ceil(MIN_STEPS / math.ceil(len(train.labels) / STEP_TOKENS)))
        opt = {l: torch.optim.Adam([w[l]], lr=LR) for l in layers}
        sched = None
    with LayerTransfer(torch, enabled=os.environ.get("MOSV_ROUTER_GPU_PREFETCH") == "1") as transfer:
        for _ in range(epochs):
            for xs, y, answer in train.pieces(rng.sample(range(train.count), train.count)):
                y = torch.from_numpy(y).cuda()
                ans = torch.from_numpy(answer.astype(np.int64)).cuda()
                order = torch.randperm(len(y), device="cuda")
                for l, x in transfer.layers(xs, layers):
                    for part in order.split(STEP_TOKENS):
                        xb = (
                            torch.nn.functional.normalize(x[part].float(), p=2, dim=-1) * 16.0
                            if use_unit else x[part].float() * scale[l]
                        )
                        per_tok = torch.nn.functional.cross_entropy(xb @ w[l].T, y[part], reduction="none")
                        tw = w_table[ans[part], y[part]]
                        loss = (per_tok * tw).sum() / tw.sum().clamp_min(1e-6)
                        if not use_unit:
                            loss = loss + L2 * (w[l] ** 2).sum()
                        opt[l].zero_grad()
                        loss.backward()
                        opt[l].step()
                        if sched is not None:
                            sched[l].step()
                    del x
    gate = {l: w[l].detach() * scale[l] for l in layers}  # what llama.cpp multiplies the raw input with
    earlier = {l: steer.gate[l].detach().float().cpu().cuda() for l in layers}
    picked, picked_earlier, wanted, in_answer = {l: [] for l in layers}, {l: [] for l in layers}, [], []
    with torch.no_grad():
        for xs, y, answer in check.pieces():
            for l in layers:
                picked[l].append(routed(torch, xs[l], gate[l]))
                picked_earlier[l].append(routed(torch, xs[l], earlier[l]))
            wanted.append(torch.from_numpy(y))
            in_answer.append(torch.from_numpy(answer))
    wanted, in_answer = torch.cat(wanted), torch.cat(in_answer)
    accuracy, kept = {}, {}
    for l in layers:
        accuracy[l] = report(steer.classes, torch.cat(picked[l]), wanted, in_answer)
        before = report(steer.classes, torch.cat(picked_earlier[l]), wanted, in_answer)
        if keep_better and mean_share(before) >= mean_share(accuracy[l]):
            accuracy[l], kept[l] = before, "earlier"
            continue
        kept[l] = "fitted"
        steer.gate[l].copy_(gate[l].cpu())  # through the CPU: the layer may be on another card (two_cards.py); this matrix is written into the GGUF as the layer's router
    sampled = len(train.labels)
    train.remove()
    check.remove()
    del w, gate, earlier, opt
    torch.cuda.empty_cache()  # give the pieces' memory back: the next pass (tune: the next layer) needs it for the model's activations
    return {"sampled_tokens": sampled, "epochs": epochs, "held_out_accuracy": accuracy, **({"kept": kept} if keep_better else {})}


class LayerTransfer:
    """Stage one upcoming FP16 layer through pinned RAM while the current layer fits."""

    def __init__(self, torch, *, enabled: bool):
        self.torch = torch
        self.enabled = enabled

    def __enter__(self):
        if self.enabled:
            self.device = self.torch.cuda.current_device()
            self.copy_stream = self.torch.cuda.Stream(device=self.device)
            self.worker = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *_):
        if self.enabled:
            self.worker.shutdown()
            self.copy_stream.synchronize()

    def upload(self, source):
        with self.torch.cuda.device(self.device), self.torch.cuda.stream(self.copy_stream):
            pinned = self.torch.from_numpy(source).pin_memory()
            tensor = pinned.to(device=self.device, non_blocking=True)
            ready = self.copy_stream.record_event()
        return tensor, ready

    def layers(self, xs, layers):
        if not self.enabled:
            for layer in layers:
                yield layer, self.torch.from_numpy(xs.pop(layer)).cuda()
            return
        if not layers:
            return
        compute = self.torch.cuda.current_stream(self.device)
        upcoming = self.worker.submit(self.upload, xs.pop(layers[0]))
        previous_done = None
        for index, layer in enumerate(layers):
            tensor, ready = upcoming.result()
            compute.wait_event(ready)
            tensor.record_stream(compute)
            if index + 1 < len(layers):
                if previous_done is not None:
                    previous_done.synchronize()
                upcoming = self.worker.submit(self.upload, xs.pop(layers[index + 1]))
            yield layer, tensor
            previous_done = compute.record_event()
        previous_done.synchronize()


def routed(torch, x, gate, rows: int = 65536):
    """The class each row of `x` (a piece's inputs of one layer, on the CPU) goes to, computed on the card in parts:
    a whole piece in full precision at once took the card past its limit (Qwen3-4B on the display card)."""
    return torch.cat([(torch.from_numpy(x[i:i + rows]).cuda().float() @ gate.T).argmax(-1).cpu() for i in range(0, len(x), rows)])


def mean_share(shares: dict) -> float:
    """One number for a layer's report: the mean over its classes, prompts and answers together."""
    values = [v for part in shares.values() for v in part.values() if v is not None]
    return sum(values) / len(values)


def measure(torch, model, tok, steer, held: list[dict], seed: int, cache: Path, in_ram: bool = False) -> dict:
    """How the routers in `steer` do on `held` as the model stands (experts acting, if trained): each layer's accuracy,
    and how often all layers send a token to the same expert."""
    check = MemStore(steer.layers) if in_ram else Store(cache / "measure", steer.layers)
    collect(torch, model, steer, tokenize_rows(tok, held, steer.classes), random.Random(seed), check)
    picked, wanted, in_answer = {l: [] for l in steer.layers}, [], []
    with torch.no_grad():
        for xs, y, answer in check.pieces():
            for l in steer.layers:
                picked[l].append(routed(torch, xs[l], steer.gate[l].float().cpu().cuda()))
            wanted.append(torch.from_numpy(y))
            in_answer.append(torch.from_numpy(answer))
    check.remove()
    torch.cuda.empty_cache()
    picked, wanted, in_answer = {l: torch.cat(v) for l, v in picked.items()}, torch.cat(wanted), torch.cat(in_answer)
    return {"held_out_accuracy": {l: report(steer.classes, picked[l], wanted, in_answer) for l in steer.layers},
            **agreement(torch, list(picked.values()), wanted)}


def agreement(torch, picks: list, wanted) -> dict:
    """Share of tokens that all layers send to one expert, and to the right one."""
    same = torch.stack([p == picks[0] for p in picks]).all(0)
    return {"layers_agree": round(float(same.float().mean()), 4),
            "layers_agree_and_right": round(float((same & (picks[0] == wanted)).float().mean()), 4)}


WEAK = 0.5  # a class routed right less often than this at a layer is reported: its expert would mostly not act there


def weak_spots(accuracy: dict) -> list[str]:
    """One line per (layer, prompt or answer, class) of a router report that is under WEAK. Read them before training
    experts on this router: twice a fitting bug showed up only here (classes at 0.4-9 %)."""
    return [f"layer {layer} {part} {name}: {share:.0%}" for layer, parts in accuracy.items() for part, shares in parts.items()
            for name, share in shares.items() if share is not None and share < WEAK]


def report(classes: list[str], picked, wanted, in_answer) -> dict:
    """Share of held-out tokens sent to the right expert, per class: in prompts and in answers (None = no such text)."""
    share = lambda keep: round(float((picked[keep] == wanted[keep]).float().mean()), 4) if bool(keep.any()) else None  # noqa: E731
    return {part: {name: share(inside & (wanted == k)) for k, name in enumerate(classes)}
            for part, inside in (("prompt", ~in_answer), ("answer", in_answer))}
