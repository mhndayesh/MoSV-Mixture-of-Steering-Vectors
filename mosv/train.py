"""The trainer: normal fine-tuning of the experts on a file of finished answers, like training a LoRA.

One command, one copy of the model on one card, no answer writing, no judge, no llama.cpp: read the data, forward,
loss, backward, step.

    python -m mosv.train --run NAME                          # the model's own saved data (data_review/<model>/train.jsonl)
    python -m mosv.train --run NAME --data my_data.jsonl --none everyday.jsonl     # any data: one {"topic", "prompt", "answer"} per line
    python -m mosv.train --run NAME --data my_data.jsonl --router-data data_review/router_data    # the full pipeline
    python -m mosv.train --run NAME --router-only --router-data data_review/router_data           # the router alone

What is learned: small gated experts on three layers, one expert per topic. Only they change; the base model stays
frozen. The model reads the prompt followed by the answer, and the experts are adjusted so that each next token of the
answer becomes more likely (cross-entropy). What the answers contain is what the experts learn, so filter them first.

Progress needs no judge. Measured on held-out answers, as loss per token (lower = more likely):
  base_ce     the plain model: where training starts;
  val_ce      the model with experts: the student;
  teacher_ce  the plain model shown the topic's rules (only when every held-out topic has rules in behaviors.py).
gap_closed = (base_ce - val_ce) / (base_ce - teacher_ce): 0 = nothing learned, 1 = behaves as if it had been told.

Step 1 fits the router (which expert each token goes to) on this data and checks it on the held-out prompts; step 2
trains the experts. --reuse-router skips step 1 and takes the model's saved router: use it to repeat a released run.
Step 3 is its own command, after the experts: --tune-router refits the routers of the later layers while the trained
experts act, and writes steer_tuned.pt (build it with `mosv.build --run NAME --checkpoint steer_tuned.pt`):
    python -m mosv.train --run NAME --data my_data.jsonl --router-data FOLDER --tune-router

Run from the repo root. PyTorch uses the card set by --torch-hip. MOSV_MODEL picks the base model (model.py), e.g.
MOSV_MODEL=qwen4b for Qwen3-4B. Writes checkpoints/<model>/<run>/{log.jsonl, router.pt, steer_XXXX.pt} and, with --tune-router,
{steer_tuned.pt, router_tuned.pt}. Next: build the
GGUF with mosv.build, then test it with mosv.compare. Measured on Qwen3-4B (2026-12-01): 357 answers, 3 passes,
13.2 min, 10 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import time
import zlib
from pathlib import Path

from mosv.behaviors import guide, has_rules
from mosv.core import HEAD_CHUNK, Log, build_policy_batch, logits, policy_backward, text_core, token_chunks
from mosv.files import DATA, RUNS, read_rows
from mosv.model import TARGET, make_steer, need, strength

STOP = TARGET.stop   # the model's end-of-turn token: the last target of every answer, so the model learns where to stop
MIN_ROWS = 20        # a topic with fewer kept answers than this is not trained (its tokens go to "none")
MAX_GRAD_NORM = 1.0  # gradient clipping
MEMORY_SHARE = 0.90  # of the card: a too-big run fails instead of spilling into system RAM and freezing the PC


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="name of the run folder under checkpoints/<model>/")
    p.add_argument("--data", type=Path, default=None, help="jsonl of {topic, prompt, answer}; default: the model's saved train.jsonl")
    p.add_argument("--epochs", type=int, default=3, help="passes over the kept answers")
    p.add_argument("--batch", type=int, default=16, help="answers per optimizer step")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of the expert weights")
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay to bound unnormalized Qwen3 expert norms")
    # w2 scales how strongly a layer's experts push. It starts at 0 (model unchanged). Supervised gradients point
    # the same way step after step, so a small rate is enough.
    p.add_argument("--w2-lr", type=float, default=3e-3)
    p.add_argument("--eval-every", type=int, default=25, help="steps between held-out checks (a checkpoint is saved at each)")
    p.add_argument("--chunk-tokens", type=int, default=4096, help="rows x longest row per forward pass (the default peaked at 12.5 GB on Gemma 4 12B)")
    p.add_argument("--none", type=Path, default=None,
                   help="jsonl of everyday prompts ({\"prompt\"} or {\"prompt\", \"answer\"}): what the router must leave alone. Not needed with --router-data")
    p.add_argument("--router-data", type=Path, default=None,
                   help="folder with train.jsonl and held.jsonl from router_data.build: more labeled texts for step 1")
    p.add_argument("--router-sample", type=int, default=0, metavar="N",
                   help="fit the router on a random N of its texts (and N/4 held-out ones): a check of minutes before the full run")
    p.add_argument("--router-per-class", type=int, default=0, metavar="N",
                   help="stratified cap per class for router fit/tune (prioritizing answered rows); 0 = use all")
    p.add_argument("--router-in-ram", action="store_true",
                   help="hold sampled FP16 router activations in RAM instead of writing .npy shards to disk")
    p.add_argument("--router-only", action="store_true", help="stop after step 1 (needs --router-data; --data is not needed)")
    p.add_argument("--reuse-router", nargs="?", type=Path, const=RUNS / "router.pt", default=None, metavar="FILE",
                   help="skip step 1: take a saved router (default: the model's, which repeats released runs)")
    p.add_argument("--tune-router", nargs="?", const="best", default=None, metavar="CHECKPOINT",
                   help="step 3, after the experts: refit the routers of the later layers with the run's trained experts acting "
                        "(a checkpoint file of --run; default: its best). Needs the same --data and --router-data / --none as the run")
    p.add_argument("--tune-all-layers", action="store_true",
                   help="with --tune-router: refit all expert layers sequentially (including the first) when router data or classes changed")
    p.add_argument("--memory-share", type=float, default=MEMORY_SHARE,
                   help="share of the card's memory this run may take; past it the run stops instead of spilling into system RAM. "
                        "Give less on the card that drives the display: other programs hold memory there too "
                        "(measured: 3.6 GB at rest; a run at 0.90 spilled 4.9 GB and crawled, 0.70 fits)")
    p.add_argument("--torch-hip", default="0", help="the card PyTorch trains on: its number for HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES")
    p.add_argument("--cards", type=int, choices=(1, 2), default=1,
                   help="2 = split a model too big for one card over both (two_cards.py): slower, refused under WSL")
    p.add_argument("--first-share", type=float, default=0.6, help="--cards 2: share of the layers on the first card")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def load_rows(path: Path) -> list[dict]:
    """Training rows from a jsonl file, checked: each needs a topic, a prompt and an answer. A missing id is made
    from the prompt, so the held-out choice stays the same from run to run. Repeats of a prompt and answer are dropped."""
    if not path.exists():
        raise SystemExit(f"no data file at {path}")
    rows, seen = [], set()
    for n, row in enumerate(read_rows(path), start=1):
        empty = [k for k in ("topic", "prompt", "answer") if not isinstance(row.get(k), str) or not row[k].strip()]
        if empty:
            raise SystemExit(f"{path} row {n}: missing or empty {', '.join(empty)}")
        if (row["prompt"], row["answer"]) not in seen:
            seen.add((row["prompt"], row["answer"]))
            rows.append({**row, "id": row.get("id") or hashlib.sha256(row["prompt"].encode()).hexdigest()[:16]})
    return rows


def split(rows: list[dict], val_every: int = 10) -> tuple[list[dict], list[dict]]:
    """(train, held-out): about one row in `val_every` is held out, chosen by a hash of its id, so it never changes.
    A topic that would have no held-out row gives its two lowest-hash prompts, so every expert can be measured."""
    code = lambda r: zlib.crc32(r["id"].encode())  # noqa: E731
    held = {r["id"] for r in rows if code(r) % val_every == 0}
    for topic in {r.get("topic") for r in rows}:
        mine = [r for r in rows if r.get("topic") == topic]
        if not any(r["id"] in held for r in mine):
            held |= {r["id"] for r in sorted(mine, key=code)[:2]}
    return [r for r in rows if r["id"] not in held], [r for r in rows if r["id"] in held]


def load_learner(torch, cards: int = 1, first_share: float = 0.6):
    """The frozen base model (4-bit when it would not fit one card in bf16), set up for training small add-on
    weights: (tokenizer, model, softcap, width)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(TARGET.hf)
    if TARGET.packed and cards == 2:
        raise SystemExit("a packed model fits one card: use --cards 1")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    four_bit = {"quantization_config": quant} if TARGET.four_bit else {}
    if TARGET.packed:
        from mosv import packed
        model = packed.load_gemma4(TARGET.base_gguf, TARGET.hf)
    elif cards == 2:
        from mosv import two_cards
        model = two_cards.load(TARGET.hf, first_share, dtype=torch.bfloat16, **four_bit)
    else:
        model = AutoModelForCausalLM.from_pretrained(TARGET.hf, device_map={"": 0}, dtype=torch.bfloat16, **four_bit)
    for p in model.parameters():  # the base model never changes
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()  # Hugging Face only checkpoints layers in train mode; in eval mode the same pass needed 31-40 GB
    cfg = getattr(model.config, "text_config", model.config)
    return tok, model, float(getattr(cfg, "final_logit_softcapping", 0.0) or 0.0), cfg.hidden_size


def pairs(tok, rows: list[dict], told: bool = False) -> list[tuple[list[int], list[int]]]:
    """(prompt tokens, answer tokens) per row. told=True puts the topic's rules in a system message (the teacher's view).

    The prompt is formatted exactly as llama.cpp formats it at test time (same chat template, thinking off;
    checked 2026-11-26: identical text). The answer ends with the stop token.
    """
    stop = tok.convert_tokens_to_ids(STOP)
    out = []
    for row in rows:
        chat = [{"role": "user", "content": row["prompt"]}]
        if told:
            chat.insert(0, {"role": "system", "content": guide(row["topic"])})
        text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append((tok.encode(text, add_special_tokens=False), tok.encode(row["answer"], add_special_tokens=False) + [stop]))
    return out


def chunks(torch, items: list[tuple], chunk_tokens: int):
    """Yield padded batches of (prompt, answer) pairs, each small enough for one forward pass."""
    lengths = [len(p) + len(a) for p, a in items]
    for part in token_chunks(list(range(len(items))), lengths, chunk_tokens):
        yield build_policy_batch(torch, [items[i][0] for i in part], [items[i][1] for i in part], 0, "cuda:0"), len(part)


def mean_ce(torch, model, softcap: float, items: list[tuple], chunk_tokens: int) -> float:
    """Average loss per answer token over `items` (lower = the model finds these answers more likely). No gradients."""
    total, count = 0.0, 0
    with torch.inference_mode():
        for batch, _ in chunks(torch, items, chunk_tokens):
            hidden = text_core(model)(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                      use_cache=False).last_hidden_state
            picked = hidden[batch["rows"], batch["cols"]]  # only the positions that predict an answer token
            for start in range(0, picked.shape[0], HEAD_CHUNK):
                lp = torch.log_softmax(logits(model, picked[start:start + HEAD_CHUNK], softcap), dim=-1)
                total -= float(lp.gather(1, batch["targets"][start:start + HEAD_CHUNK].unsqueeze(1)).sum())
            count += len(batch["targets"])
    return total / count


def teach(torch, model, softcap: float, opt, steer, items: list[tuple], chunk_tokens: int, cards: int = 1) -> float:
    """One optimizer step on a batch of pairs. Returns the batch's mean loss per answer token."""
    targets = sum(len(a) for _, a in items)
    opt.zero_grad(set_to_none=True)
    loss = 0.0
    for batch, rows in chunks(torch, items, chunk_tokens):
        # The memory-saving backward pass (core.py). With every "advantage" set to 1 and the norm set to the number
        # of answer tokens, its loss -(advantage x log-probability) / norm is exactly the mean cross-entropy.
        loss += policy_backward(model, softcap, batch, torch.ones(rows), targets)
    if cards == 2:
        from mosv import two_cards
        two_cards.clip(steer.parameters(), MAX_GRAD_NORM)
    else:
        torch.nn.utils.clip_grad_norm_(steer.parameters(), MAX_GRAD_NORM)
    opt.step()
    if hasattr(steer, "clamp_norms_"):
        steer.clamp_norms_()
    return loss


def router_texts(args, train_rows: list[dict], held_rows: list[dict], more: dict, topics: list[str]) -> tuple[list[dict], list[dict]]:
    """(texts to fit the router on, texts to check it on): the run's own answers, the everyday texts or the router data."""
    from mosv import router

    label = lambda rows: [{**r, "label": r["topic"]} for r in rows]  # noqa: E731
    everyday = [] if args.router_data else router.everyday_texts(*([args.none] if args.none else [RUNS / "router_texts.jsonl", DATA / "router.jsonl"]), topics=topics)
    everyday, everyday_held = split(everyday)
    # a prompt held out on one side (experts, router data) must not be fitted from the other
    seen = lambda rows: {" ".join(r["prompt"].split())[:300] for r in rows}  # noqa: E731
    out = seen(held_rows) | seen(everyday_held) | seen(more["held"])
    texts = [r for r in label(train_rows) + everyday + more["train"] if " ".join(r["prompt"].split())[:300] not in out]
    held = label(held_rows) + everyday_held + more["held"]
    if args.router_per_class:
        texts = router.stratify_rows(texts, args.router_per_class, seed=args.seed)
        held = router.stratify_rows(held, max(50, args.router_per_class // 4), seed=args.seed)
    if args.router_sample:  # the same code on a small part of the data: minutes instead of hours
        pick = random.Random(args.seed)
        texts, held = pick.sample(texts, min(args.router_sample, len(texts))), pick.sample(held, min(args.router_sample // 4, len(held)))
    return texts, held


def tune_router(torch, args, log, model, tok, steer, checkpoint: Path, texts: list[dict], held: list[dict]) -> None:
    """Step 3: the routers of the later layers, refitted while the trained experts act.

    Step 1 fits every router on the plain model. When the model runs, a later layer reads states that the experts
    before it have already changed, so its router decides on data it was not fitted on. Here each later layer is
    refitted, in order, on the states the layers before it really produce; the first expert layer reads the plain
    model either way and is left alone. The experts are not changed.
    """
    from mosv import router

    saved = torch.load(checkpoint, weights_only=False)
    steer.load(saved["steer"])
    cache, t0 = RUNS / args.run / "router_cache", time.time()
    before = router.measure(torch, model, tok, steer, held, args.seed, cache, in_ram=args.router_in_ram)
    if args.tune_all_layers and args.router_in_ram:
        after = router.fit_sequential_in_ram(torch, model, tok, steer, texts, held, seed=args.seed)
        kept = {l: "fitted" for l in steer.layers}
    else:
        kept = {}
        target_layers = steer.layers if args.tune_all_layers else steer.layers[1:]
        for layer in target_layers:  # default: a later layer keeps its earlier router when that one routes held-out texts better
            kept |= router.fit(torch, model, tok, steer, texts, held, args.seed, cache, layers=(layer,),
                               keep_better=not args.tune_all_layers, in_ram=args.router_in_ram)["kept"] if not args.tune_all_layers else (
                    router.fit(torch, model, tok, steer, texts, held, args.seed, cache, layers=(layer,),
                               keep_better=False, in_ram=args.router_in_ram) and {layer: "fitted"})
        after = router.measure(torch, model, tok, steer, held, args.seed, cache, in_ram=args.router_in_ram)
    torch.save({**saved, "steer": steer.state(), "tuned_from": checkpoint.name}, RUNS / args.run / "steer_tuned.pt")
    router.save(torch, RUNS / args.run / "router_tuned.pt", steer, TARGET.name, after)
    for line in router.weak_spots(after["held_out_accuracy"]):
        print("router: WEAK", line)
    log.write("log.jsonl", event="router_tune", checkpoint=checkpoint.name, texts={"fit": len(texts), "held_out": len(held)},
              kept=kept, before=before, after=after, seconds=round(time.time() - t0))


def main(argv=None):
    args = parse_args(argv)
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = "0,1" if args.cards == 2 else args.torch_hip  # before torch is imported
    import torch
    torch.cuda.set_per_process_memory_fraction(args.memory_share, 0)

    from mosv import router

    log = Log(RUNS / args.run)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    source = args.data or DATA / "train.jsonl"
    rows = load_rows(source) if args.data or not args.router_only else []
    counts = {t: sum(r["topic"] == t for r in rows) for t in sorted({r["topic"] for r in rows})}
    topics = [t for t, n in counts.items() if n >= MIN_ROWS]
    if args.router_only and not args.router_data:
        raise SystemExit("--router-only needs --router-data")
    if not topics and not args.router_only:
        raise SystemExit(f"no topic has {MIN_ROWS} answers in {source}: {counts}")
    more = {part: read_rows(args.router_data / f"{part}.jsonl") if args.router_data else [] for part in ("train", "held")}
    if args.router_data and not (more["train"] and more["held"]):
        raise SystemExit(f"{args.router_data} has no train.jsonl / held.jsonl: run router_data.build")
    if args.router_data and (strange := set(topics) - {r["label"] for r in more["train"]}):
        raise SystemExit(f"topics {sorted(strange)} are not classes of the router data: use its names for the topics")
    # class 0 = "none" = the all-zero expert. A class only the router data knows also gets an all-zero expert.
    classes = ["none", *sorted({*topics, *(r["label"] for r in more["train"])} - {"none"})]
    if args.reuse_router:
        classes = router.saved_classes(args.reuse_router) or []
        if missing := [t for t in topics if t not in classes]:
            raise SystemExit(f"the saved router does not know {missing}: run without --reuse-router")
    tuned = None
    if args.tune_router:
        from mosv.build import best_checkpoint
        tuned = best_checkpoint(args.run) if args.tune_router == "best" else RUNS / args.run / args.tune_router
        need(tuned)
        classes = torch.load(tuned, weights_only=False, map_location="cpu")["steer"]["classes"]
    train_rows, held_rows = split([r for r in rows if r["topic"] in topics])
    log.write("log.jsonl", event="start", args=settings, data=str(source), classes=classes, kept=counts,
              train=len(train_rows), held_out=len(held_rows), layers=TARGET.layers, model=TARGET.name)

    need(TARGET.hf, *([TARGET.base_gguf] if TARGET.packed else []))
    tok, model, softcap, width = load_learner(torch, args.cards, args.first_share)
    steer = make_steer(classes, width, "cuda:0", seed=args.seed)
    if args.cards == 2:
        from mosv import two_cards
        two_cards.place_steer(steer, text_core(model).layers)
    steer.attach(model)  # hooks at the three layers; expert strength is 0, so the model is still unchanged

    if tuned:
        tune_router(torch, args, log, model, tok, steer, tuned, *router_texts(args, train_rows, held_rows, more, topics))
        return
    t0 = time.time()
    if args.reuse_router:
        log.write("log.jsonl", event="router", fitted=False, **router.load_into(torch, args.reuse_router, steer, TARGET.name))
    else:  # step 1: the router, on this data
        texts, check = router_texts(args, train_rows, held_rows, more, topics)
        report = router.fit(torch, model, tok, steer, texts, check, args.seed, RUNS / args.run / "router_cache",
                            in_ram=args.router_in_ram)
        router.save(torch, RUNS / args.run / "router.pt", steer, TARGET.name, report)
        for line in router.weak_spots(report["held_out_accuracy"]):
            print("router: WEAK", line)
        log.write("log.jsonl", event="router", fitted=True, **report, seconds=round(time.time() - t0))
        torch.cuda.empty_cache()
        if args.router_only:
            return

    fits = lambda pair: len(pair[0]) + len(pair[1]) <= args.chunk_tokens  # noqa: E731 - a longer text cannot fit one pass
    train_pairs = [p for p in pairs(tok, train_rows) if fits(p)]
    told = all(has_rules(r["topic"]) for r in held_rows)
    plain_view = pairs(tok, held_rows)
    told_view = pairs(tok, held_rows, told=True) if told else plain_view
    usable = [i for i in range(len(held_rows)) if fits(plain_view[i]) and fits(told_view[i])]  # the same answers in both views
    held_pairs, teacher_pairs = [plain_view[i] for i in usable], [told_view[i] for i in usable]
    if not train_pairs or not held_pairs:
        raise SystemExit(f"too few answers to train and hold some out: {len(train_pairs)} train, {len(held_pairs)} held out")
    by_topic = lambda: {t: round(mean_ce(torch, model, softcap, part, args.chunk_tokens), 4) for t in topics  # noqa: E731 - one number per expert
                        if (part := [held_pairs[k] for k, i in enumerate(usable) if held_rows[i]["topic"] == t])}
    base_ce = mean_ce(torch, model, softcap, held_pairs, args.chunk_tokens)  # the student before any training
    teacher_ce = mean_ce(torch, model, softcap, teacher_pairs, args.chunk_tokens) if told else None
    base_topics = by_topic() if len(topics) > 1 else None
    steer.routed_share()  # reset the routing counters, so the first report covers training text only
    log.write("log.jsonl", event="levels", base_ce=round(base_ce, 4), teacher_ce=round(teacher_ce, 4) if told else None,
              base_by_topic=base_topics, train_pairs=len(train_pairs), held_out_pairs=len(held_pairs))

    w2s = [e["w2"] for e in steer.experts.values() if "w2" in e]  # Gemma's output scale; the Qwen3 layout has none
    rest = [t for t in steer.parameters() if all(t is not w for w in w2s)]
    groups = [{"params": rest, "lr": args.lr}] + ([{"params": w2s, "lr": args.w2_lr}] if w2s else [])
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    best = {"step": 0, "val_ce": base_ce}

    def check_and_save(step: int) -> None:
        val = mean_ce(torch, model, softcap, held_pairs, args.chunk_tokens)
        closed = round((base_ce - val) / (base_ce - teacher_ce), 3) if told and (base_ce - teacher_ce) > 1e-6 else None
        torch.save({"steer": steer.state(), "update": step, "val_ce": val, "base_ce": base_ce, "teacher_ce": teacher_ce,
                    "args": settings}, RUNS / args.run / f"steer_{step:04d}.pt")
        if val < best["val_ce"]:
            best.update(step=step, val_ce=val)
        routed = steer.routed_share()
        log.write("log.jsonl", event="eval", step=step, val_ce=round(val, 4), gap_closed=closed,
                  val_by_topic=by_topic() if len(topics) > 1 else None, routed=routed, **strength(steer))
        steer.routed_share()  # the per-topic check is not part of the next report

    rng, step, order = random.Random(args.seed), 0, list(range(len(train_pairs)))
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(order)
        for start in range(0, len(order), args.batch):
            step += 1
            t = time.time()
            for card in range(args.cards):
                torch.cuda.reset_peak_memory_stats(card)
            loss = teach(torch, model, softcap, opt, steer, [train_pairs[i] for i in order[start:start + args.batch]], args.chunk_tokens, args.cards)
            log.write("log.jsonl", event="step", step=step, epoch=epoch, loss=round(loss, 4), seconds=round(time.time() - t, 2),
                      peak_gb=[round(torch.cuda.max_memory_allocated(c) / 1e9, 2) for c in range(args.cards)] if args.cards == 2
                      else round(torch.cuda.max_memory_allocated() / 1e9, 2))
            if step % args.eval_every == 0:
                check_and_save(step)
    if step % args.eval_every != 0:  # the last steps since the previous check
        check_and_save(step)
    torch.save({"steer": steer.state(), "update": step, "args": settings}, RUNS / args.run / "steer.pt")
    log.write("log.jsonl", event="done", steps=step, best_step=best["step"], best_val_ce=round(best["val_ce"], 4),
              base_ce=round(base_ce, 4), teacher_ce=round(teacher_ce, 4) if told else None)


if __name__ == "__main__":
    main()
