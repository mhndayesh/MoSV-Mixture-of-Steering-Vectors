"""Make training answers: the base model answers your prompts while it is told each topic's rules.

    python -m v6_0_1.make_answers --prompts prompts.jsonl --out answers.jsonl            # prompts: {"topic", "prompt"} per line
    python -m v6_0_1.make_answers --prompts prompts.jsonl --out answers.jsonl --check    # keep only answers that show the habits

Kept: answers that finished by themselves and are not a loop. With --check (Claude Haiku, needs a key): also all guards
and three quarters of the checks. Finished answers are saved at once; a rerun writes only what is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from collections import Counter
from pathlib import Path

from v6_0_1 import answers, checks
from v6_0_1.behaviors import has_rules
from v6_0_1.files import append_row, read_rows
from v6_0_1.model import TARGET


def load(path: Path) -> list[dict]:
    rows = []
    for n, r in enumerate(read_rows(path), start=1):
        if not r.get("topic") or not r.get("prompt"):
            raise SystemExit(f"{path} row {n}: needs a topic and a prompt")
        if not has_rules(r["topic"]):
            raise SystemExit(f"{path} row {n}: topic {r['topic']!r} has no rules (add it to topics.toml)")
        rows.append({"id": r.get("id") or hashlib.sha256(r["prompt"].encode()).hexdigest()[:16], "topic": r["topic"], "prompt": r["prompt"]})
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="keep only answers that pass the topic's checks (Claude Haiku)")
    p.add_argument("--card", help="write on this llama.cpp device only, e.g. Vulkan0")
    args = p.parse_args(argv)
    rows, raw = load(args.prompts), args.out.with_suffix(".raw.jsonl")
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
