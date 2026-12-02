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
import random
import shutil
import threading
from pathlib import Path

import numpy as np

from mosv.core import prompt_ids, text_core

POSITIONS = {False: 16, True: 128}  # token positions sampled from a text without / with an answer
SHARD_BYTES = 2_500_000_000  # the hidden states go to disk in pieces of this size; with one piece being written or read
                             # ahead, RAM holds at most two: 5 GB however much data there is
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


def collect(torch, model, steer, items: list[tuple], rng: random.Random, store: Store) -> None:
    """Run the (class index, prompt tokens, answer tokens) texts through the model in batches; put the router inputs of
    the store's layers, at sampled tokens, into `store`. Before the experts are trained their strength is zero, so
    these are the base model's hidden states. With trained experts in `steer` they act as they will when the model
    runs (each layer's router picks), so a later layer's states are the ones its router will really see."""
    from mosv.model import router_hooks

    def stop(*_):
        raise Done

    core, grabbed = text_core(model), {}
    hooks = [*router_hooks(core, steer, grabbed), core.layers[max(store.layers) + 1].register_forward_pre_hook(stop)]
    texts = sorted(((label, len(head), (head + answer)[:MAX_TOKENS]) for label, head, answer in items), key=lambda t: len(t[2]))
    try:
        for batch in mixed_batches(texts, rng):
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
            picks = [sorted(rng.sample(range(len(full)), min(POSITIONS[len(full) > head], len(full)))) for _, head, full in batch]
            rows = torch.tensor([j for j, pos in enumerate(picks) for _ in pos], device="cuda:0")
            cols = torch.tensor([p for pos in picks for p in pos], device="cuda:0")
            # grabbed[l] is on its layer's card (--cards 2 puts some layers on the second one); already scaled as llama.cpp scales it
            store.add({l: grabbed[l][same_card(rows, grabbed[l]), same_card(cols, grabbed[l])].half().cpu().numpy() for l in store.layers},
                      [label for (label, _, _), pos in zip(batch, picks) for _ in pos],
                      [p >= head for (_, head, _), pos in zip(batch, picks) for p in pos])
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


def fit(torch, model, tok, steer, rows: list[dict], held: list[dict], seed: int, cache: Path, layers=None, keep_better: bool = False) -> dict:
    """Fit steer.gate from labeled texts ({"label", "prompt", "answer" (may be missing)}); returns its accuracy on
    `held`, per layer. Nothing is cut to equal sizes: every class counts the same in the loss. The hidden states pass
    through `cache` on disk (Store), so memory stays flat however many texts there are.

    layers = only these layers are read and fitted (default: all). The router tune fits one layer at a time, each on
    the states that the already-tuned layers before it produce. keep_better = a layer keeps the router it had when
    that one routes the held-out texts better (mean over classes), so a tune can not make a layer worse."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if missing := set(steer.classes) - {r["label"] for r in rows}:
        raise SystemExit(f"router: no texts for {sorted(missing)}")
    item = lambda r: (steer.classes.index(r["label"]), *tokens(tok, r))  # noqa: E731
    layers = tuple(layers or steer.layers)
    need = (sum(POSITIONS[bool(r.get("answer"))] for r in rows + held) * steer.width * 2 * len(layers))
    if shutil.disk_usage(cache.parent if cache.parent.exists() else Path.cwd()).free < need * 1.2:
        raise SystemExit(f"router: about {need / 1e9:.0f} GB of free disk needed for the hidden states in {cache}")
    train, check = Store(cache / "train", layers), Store(cache / "held", layers)
    collect(torch, model, steer, [item(r) for r in rows], rng, train)
    collect(torch, model, steer, [item(r) for r in held], rng, check)
    return {"texts": {"fit": len(rows), "held_out": len(held)}, **fit_pieces(torch, steer, train, check, rng, keep_better)}


def fit_pieces(torch, steer, train: Store, check: Store, rng: random.Random, keep_better: bool = False) -> dict:
    """The fit itself, from the pieces on disk: no model needed. A fit whose process died after the texts were read
    can be finished from its cache with Store.reopen."""
    n, layers = len(steer.classes), train.layers
    counts = np.bincount(np.asarray(train.labels), minlength=n)
    weight = torch.tensor(len(train.labels) / (n * np.maximum(counts, 1)), dtype=torch.float32, device="cuda")  # every class counts the same
    # The fit works on inputs scaled to size 1, and the scale is folded into the saved matrix afterwards (the same
    # linear map, so llama.cpp needs nothing new). Gemma hands its router vectors of length 1, numbers of about
    # 1/sqrt(width): unscaled, the same settings left its routers underfit (first layer, 7,000 texts: 43 % of the
    # fitted tokens right, 77 % with the scale).
    scale = {l: train.unit_scale(l) for l in layers}
    w = {l: torch.zeros(n, steer.width, device="cuda", requires_grad=True) for l in layers}
    opt = {l: torch.optim.Adam([w[l]], lr=LR) for l in layers}
    epochs = max(EPOCHS, math.ceil(MIN_STEPS / math.ceil(len(train.labels) / STEP_TOKENS)))
    for _ in range(epochs):
        for xs, y, _ in train.pieces(rng.sample(range(train.count), train.count)):
            y = torch.from_numpy(y).cuda()
            order = torch.randperm(len(y), device="cuda")
            for l in layers:  # one layer of one piece on the card at a time
                x = torch.from_numpy(xs.pop(l)).cuda()
                for part in order.split(STEP_TOKENS):
                    loss = torch.nn.functional.cross_entropy(x[part].float() * scale[l] @ w[l].T, y[part], weight=weight) + L2 * (w[l] ** 2).sum()
                    opt[l].zero_grad()
                    loss.backward()
                    opt[l].step()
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


def routed(torch, x, gate, rows: int = 65536):
    """The class each row of `x` (a piece's inputs of one layer, on the CPU) goes to, computed on the card in parts:
    a whole piece in full precision at once took the card past its limit (Qwen3-4B on the display card)."""
    return torch.cat([(torch.from_numpy(x[i:i + rows]).cuda().float() @ gate.T).argmax(-1).cpu() for i in range(0, len(x), rows)])


def mean_share(shares: dict) -> float:
    """One number for a layer's report: the mean over its classes, prompts and answers together."""
    values = [v for part in shares.values() for v in part.values() if v is not None]
    return sum(values) / len(values)


def measure(torch, model, tok, steer, held: list[dict], seed: int, cache: Path) -> dict:
    """How the routers in `steer` do on `held` as the model stands (experts acting, if trained): each layer's accuracy,
    and how often all layers send a token to the same expert."""
    check = Store(cache / "measure", steer.layers)
    collect(torch, model, steer, [(steer.classes.index(r["label"]), *tokens(tok, r)) for r in held], random.Random(seed), check)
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
