"""The v6.0.1 method in ONE process with ONE model: it writes the answers, learns from the kept ones and is tested.

    write   the plain model (experts off) answers every training prompt: 1 plain and --copies told answers
    check   Haiku's yes/no checks (v6_0_1/checks.py); build_data.choose keeps the same answers it always kept
    train   forward and backward through that same model object; only the experts change
    test    the same object, experts on, answers the dev prompts; the plain model's dev answers are the baseline

Nothing of the method changed: rules, checks, keep rule, router, loss, optimizer and sampling are v6_0_1's own code.
What went away: the llama.cpp writer, its second (Q8) copy of the model, and the GGUF build between training and dev.
The checkpoint has the v6_0_1 format, so `python -m v6_0_1.evaluate` still runs the locked test on the shipped GGUF.

Run (ai-training-rocm-windows venv, repo root, one free card):
    $env:MOSV_MODEL = "qwen4b"
    python -m one_model.train --run NAME --topics debugging system_design --per-topic 300
A rerun of the same NAME reuses the answers and checks already saved.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

MEMORY_SHARE = 0.90   # of the card; more than this fails instead of spilling into system RAM
MAX_NEW = 2048        # answer tokens at most (the locked baseline's cap)
LOOP_EVERY = 64       # tokens between looks for an answer that repeats itself


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--topics", nargs="+", required=True, help="topics that passed the gate")
    p.add_argument("--per-topic", type=int, default=300)
    p.add_argument("--copies", type=int, default=2, help="told answers per prompt")
    p.add_argument("--dev", type=int, default=60, help="dev prompts per topic")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--chunk-tokens", type=int, default=4096)
    p.add_argument("--torch-hip", default="0", help="HIP 0 = the card without the display")
    p.add_argument("--seed", type=int, default=6)
    return p.parse_args(argv)


def wanted(rows: list[dict], plan: dict[str, int], done: set) -> list[tuple]:
    """(row, variant, copy) still to be written."""
    return [(row, variant, copy) for row in rows for variant, copies in plan.items() for copy in range(copies)
            if (row["id"], variant, copy) not in done]


def write(tok, writer, rows: list[dict], plan: dict[str, int], out: Path, seed: int, sampling: dict) -> list[dict]:
    """Answer every prompt as planned, saving each answer the moment it ends. Returns all answers in `out`."""
    from one_model.writer import Job
    from reports.answer_v5 import is_loop
    from v6_0_1.answers import job_seed
    from v6_0_1.files import append_row, read_rows
    from v6_0_1.train import pairs

    todo = wanted(rows, plan, {(r["id"], r["variant"], r["copy"]) for r in read_rows(out)})
    jobs, about = [], {}
    for row, variant, copy in todo:
        prompt, _ = pairs(tok, [{**row, "answer": ""}], told=variant == "told")[0]
        job = Job(prompt, MAX_NEW, job_seed(seed, row["id"], variant, copy))
        jobs.append(job)
        about[id(job)] = (row, variant, copy)

    def save(job) -> None:
        row, variant, copy = about[id(job)]
        append_row(out, {"id": row["id"], "topic": row["topic"], "variant": variant, "copy": copy, "prompt": row["prompt"],
                         "answer": tok.decode(job.out, skip_special_tokens=True), "tokens": len(job.out), "finish": job.finish})

    t = time.time()
    writer.run(jobs, sampling, lambda ids: len(ids) % LOOP_EVERY < 8 and is_loop(tok.decode(ids)), save)
    made = sum(len(j.out) for j in jobs)
    print(f"wrote {len(jobs)} answers, {made} tokens, {made / max(time.time() - t, 1e-9):.0f} tok/s", flush=True)
    return read_rows(out)


def keep(teach_rows: list[dict], answers: list[dict], verdicts: list[dict]) -> tuple[list[dict], dict]:
    """(kept training rows, why the others were dropped), by v6_0_1's own keep rule."""
    from v6_0_1 import checks
    from v6_0_1.build_data import choose

    passed = {checks.key(v): v["pass"] for v in verdicts}
    plain, told = {}, defaultdict(list)
    for a in answers:
        if checks.key(a) not in passed:
            continue
        behavior, guard = checks.shares(passed[checks.key(a)])
        scored = {**a, "behavior": behavior, "guard": guard}
        if a["variant"] == "plain":
            plain[a["id"]] = scored
        else:
            told[a["id"]].append(scored)
    kept, reasons = [], defaultdict(Counter)
    for row in teach_rows:
        if row["id"] not in plain or not told[row["id"]]:
            reasons[row["topic"]]["not answered or not checked"] += 1
            continue
        base = plain[row["id"]]
        best, reason = choose(base["behavior"], told[row["id"]])
        reasons[row["topic"]][reason] += 1
        if best is not None:
            kept.append({"id": row["id"], "topic": row["topic"], "prompt": row["prompt"], "answer": best["answer"],
                         "behavior": best["behavior"], "base_behavior": base["behavior"], "tokens": best["tokens"],
                         "base_tokens": base["tokens"]})
    return kept, {t: dict(c) for t, c in reasons.items()}


def train(torch, args, log, tok, model, softcap, steer, kept: list[dict], folder: Path) -> dict:
    """v6_0_1's supervised training on the kept answers. Leaves the best checkpoint's experts in `steer`."""
    from v6_0_1.model import strength
    from v6_0_1.train import mean_ce, pairs, split, teach

    train_rows, held_rows = split(kept)
    fits = lambda pair: len(pair[0]) + len(pair[1]) <= args.chunk_tokens  # noqa: E731
    train_pairs = [p for p in pairs(tok, train_rows) if fits(p)]
    plain_view, told_view = pairs(tok, held_rows), pairs(tok, held_rows, told=True)
    usable = [i for i in range(len(held_rows)) if fits(plain_view[i]) and fits(told_view[i])]
    held, teacher = [plain_view[i] for i in usable], [told_view[i] for i in usable]
    if not train_pairs or not held:
        raise SystemExit(f"too few kept answers: {len(train_pairs)} train, {len(held)} held out")
    base_ce = mean_ce(torch, model, softcap, held, args.chunk_tokens)
    teacher_ce = mean_ce(torch, model, softcap, teacher, args.chunk_tokens)
    log.write("log.jsonl", event="levels", base_ce=round(base_ce, 4), teacher_ce=round(teacher_ce, 4),
              train_pairs=len(train_pairs), held_out_pairs=len(held))
    steer.routed_share()
    opt = torch.optim.AdamW(steer.parameters(), lr=args.lr, weight_decay=0.0)
    best = {"step": 0, "val_ce": base_ce, "state": steer.state()}

    def check(step: int) -> None:
        val = mean_ce(torch, model, softcap, held, args.chunk_tokens)
        state = {"steer": steer.state(), "update": step, "val_ce": val, "base_ce": base_ce, "teacher_ce": teacher_ce, "args": vars(args)}
        torch.save(state, folder / f"steer_{step:04d}.pt")
        if val < best["val_ce"]:
            best.update(step=step, val_ce=val, state={k: v for k, v in torch.load(folder / f"steer_{step:04d}.pt", weights_only=False)["steer"].items()})
        log.write("log.jsonl", event="eval", step=step, val_ce=round(val, 4), routed=steer.routed_share(), **strength(steer),
                  gap_closed=round((base_ce - val) / max(base_ce - teacher_ce, 1e-9), 3))

    rng, step, order = random.Random(args.seed), 0, list(range(len(train_pairs)))
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(order)
        for start in range(0, len(order), args.batch):
            step, t = step + 1, time.time()
            loss = teach(torch, model, softcap, opt, steer, [train_pairs[i] for i in order[start:start + args.batch]], args.chunk_tokens)
            log.write("log.jsonl", event="step", step=step, epoch=epoch, loss=round(loss, 4), seconds=round(time.time() - t, 2))
            if step % args.eval_every == 0:
                check(step)
    if step % args.eval_every:
        check(step)
    steer.load(best["state"])
    return {"steps": step, "best_step": best["step"], "best_val_ce": round(best["val_ce"], 4),
            "base_ce": round(base_ce, 4), "teacher_ce": round(teacher_ce, 4)}


def main(argv=None) -> None:
    args = parse_args(argv)
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = args.torch_hip  # before torch is imported
    import torch
    torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE, 0)

    import v6.train
    v6.train.torch = torch
    from one_model.writer import Writer, use_fast_cores
    from v6_0_1 import checks, router
    from v6_0_1.evaluate import compare, summary
    from v6_0_1.behaviors import fingerprint
    from v6_0_1.files import RUNS, claim, prompts
    from v6_0_1.model import ROOT, TARGET, make_steer
    from v6_0_1.train import load_learner

    use_fast_cores()
    data, folder = ROOT / "data_review" / "one_model" / args.run, RUNS / args.run
    claim(data, fingerprint(), fresh=False)
    log = v6.train.Log(folder)
    classes, refit = router.plan(router.saved_classes(RUNS / "router.pt"), args.topics)
    if refit:
        raise SystemExit(f"the saved router does not know {args.topics}: fit it with v6_0_1.build_data + v6_0_1.train first")
    log.write("log.jsonl", event="start", args=vars(args), classes=classes, model=TARGET.name)

    sampling = v6.train.recommended_sampling(TARGET.hf)
    tok, model, softcap, width = load_learner(torch)  # the one model
    stop = tuple(model.generation_config.eos_token_id)
    plain_writer = Writer(model, None, stop=stop)     # the same model object, experts off

    teach_rows = [r for t in args.topics for r in prompts(t, "train", args.per_topic)]
    dev_rows = [r for t in args.topics for r in prompts(t, "dev", args.dev)]
    answers = write(tok, plain_writer, teach_rows, {"plain": 1, "told": args.copies}, data / "answers.jsonl", args.seed, sampling)
    base_dev = write(tok, plain_writer, dev_rows, {"plain": 1}, data / "dev_base.jsonl", args.seed, sampling)
    verdicts = checks.run(answers, data / "checks.jsonl")
    kept, reasons = keep(teach_rows, answers, verdicts)
    (data / "train.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept), encoding="utf-8")
    log.write("log.jsonl", event="kept", kept=len(kept), of=len(teach_rows), reasons=reasons)

    steer = make_steer(classes, width, "cuda:0", seed=0)
    router.load_into(torch, RUNS / "router.pt", steer, TARGET.name)
    steer.attach(model)                               # experts start at zero: the model is still the plain model
    result = train(torch, args, log, tok, model, softcap, steer, kept, folder)
    new_dev = write(tok, Writer(model, steer, stop=stop), dev_rows, {"plain": 1}, data / f"dev_{result['best_step']:04d}.jsonl", args.seed, sampling)
    base = summary(base_dev, checks.run(base_dev, data / "dev_base_checks.jsonl"))
    new = summary(new_dev, checks.run(new_dev, data / f"dev_{result['best_step']:04d}_checks.jsonl"))
    log.write("log.jsonl", event="done", **result, dev=compare(base, new))


if __name__ == "__main__":
    main()
