"""Make training answers: the base model answers your prompts while it is told each topic's rules.

    python -m mosv.make_answers --prompts prompts.jsonl --out answers.jsonl            # prompts: {"topic", "prompt"} per line
    python -m mosv.make_answers --prompts prompts.jsonl --out answers.jsonl --check    # keep only answers that show the habits

Kept: answers that finished by themselves and are not a loop. With --check (Claude Haiku, needs a key): also all guards
and three quarters of the checks. Finished answers are saved at once; a rerun writes only what is missing.

With --check the gate runs first (mosv/gate.py): on some prompts of each topic the model also answers plain, and a
topic whose rules make the answers pass the guard less often gets NO training answers. The experts copy the told
answers, so rules that cost soundness give a model that costs soundness; checking the kept answers one by one does
not prevent that. --no-gate skips it. A prompt may carry a "group" (its source or form): groups are gated apart.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from collections import Counter
from pathlib import Path

from mosv import answers, checks
from mosv.behaviors import has_rules
from mosv.files import append_row, read_rows
from mosv.model import TARGET


def load(path: Path, need_rules: bool = True) -> list[dict]:
    rows = []
    for n, r in enumerate(read_rows(path), start=1):
        if not r.get("topic") or not r.get("prompt"):
            raise SystemExit(f"{path} row {n}: needs a topic and a prompt")
        if need_rules and not has_rules(r["topic"]):
            raise SystemExit(f"{path} row {n}: topic {r['topic']!r} has no rules (add it to topics.toml)")
        rows.append({"id": r.get("id") or hashlib.sha256(r["prompt"].encode()).hexdigest()[:16], "topic": r["topic"], "prompt": r["prompt"],
                     **({"group": r["group"]} if r.get("group") else {})})
    if not rows:
        raise SystemExit(f"no prompts in {path}")
    return rows


def verdicts(rows: list[dict], out: Path) -> dict[str, dict]:
    """Check every answer once (cached in `out`): id -> {check: passed}."""
    done = {r["id"] for r in read_rows(out)}
    todo = [r for r in rows if r["id"] not in done]
    results = asyncio.run(checks.check_all(todo, 16)) if todo else []
    for r, v in zip(todo, results):
        if "pass" in v:
            append_row(out, {"id": r["id"], "topic": r["topic"], "pass": v["pass"]})
    if failed := [v["error"] for v in results if "error" in v]:
        raise SystemExit(f"{len(failed)} checks failed ({failed[0]}): run again, only those are repeated")
    return {r["id"]: r["pass"] for r in read_rows(out)}


def good(passed: dict[str, bool]) -> bool:
    behavior, guard = checks.shares(passed)
    return guard == 1.0 and behavior >= 0.75


def gated(rows: list[dict], out: Path, raw: Path, per_topic: int, card: str | None) -> list[dict]:
    """The rows of the topics whose rules pass the gate. The told answers the gate wrote are put into `raw`, so they
    are not written twice."""
    from mosv import gate  # here, not at the top: gate.py imports load and verdicts from this module

    name = out.with_name(out.stem + "_gate")
    report = gate.run(gate.sample(rows, per_topic), name, card)
    failed = sorted(t for t, e in report.items() if not e["passes"])
    for topic in failed:
        print(f"gate: no training answers for {topic!r}: its rules do not pass (numbers in {name.with_suffix('.json')}). "
              "Change the rules and run again, or give --no-gate to train it anyway.")
    rows = [r for r in rows if r["topic"] not in failed]
    if not rows:
        raise SystemExit("gate: every topic failed, nothing to write")
    wanted, done = {r["id"] for r in rows}, {(a["id"], a["variant"], a["copy"]) for a in read_rows(raw)}
    for a in read_rows(name.with_suffix(".answers.jsonl")):
        if a["variant"] == "told" and a["id"] in wanted and (a["id"], a["variant"], a["copy"]) not in done:
            append_row(raw, a)
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="keep only answers that pass the topic's checks (Claude Haiku)")
    p.add_argument("--card", help="write on this llama.cpp device only, e.g. Vulkan0")
    p.add_argument("--no-gate", action="store_true", help="with --check: write answers for every topic without the gate")
    p.add_argument("--gate-prompts", type=int, default=40, help="prompts per topic the gate answers plain and told")
    args = p.parse_args(argv)
    rows, raw = load(args.prompts), args.out.with_suffix(".raw.jsonl")
    if args.check and not args.no_gate:
        rows = gated(rows, args.out, raw, args.gate_prompts, args.card)
    elif not args.check:
        print("not gated: without --check nothing is judged, so what the rules cost is not measured")
    if failed := answers.record(rows, {"told": 1}, TARGET.base_gguf, raw, card=args.card):
        raise SystemExit(f"{failed} answers failed: run again, it writes only the missing ones")
    wanted = {r["id"] for r in rows}
    written = [a for a in read_rows(raw) if a["id"] in wanted]
    kept = [a for a in written if a["finish"] == "stop"]
    if args.check:
        passed = verdicts(kept, args.out.with_suffix(".checks.jsonl"))
        kept = [a for a in kept if good(passed[a["id"]])]
    args.out.unlink(missing_ok=True)
    for a in kept:
        append_row(args.out, {k: a[k] for k in ("id", "topic", "prompt", "answer")})
    print(f"kept {dict(Counter(a['topic'] for a in kept))} of {dict(Counter(a['topic'] for a in written))} -> {args.out}")


if __name__ == "__main__":
    main()
