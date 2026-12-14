"""Keep only real design questions for training answers: Haiku scores each candidate 1-5 on three points.

    python -m router_data.score --per-group 1200        # clearly labeled candidates of each group, train and held-out
Reads rows.jsonl and labels.jsonl, writes data_review/router_data/scores.jsonl; a rerun scores only what is missing.
A question qualifies with a specific situation of the asker's own (4+) and 12 of 15 points in all. Plain how-to and
definition questions fit no habit, so a model told the rules cannot show them, and the expert learns them weakly.
router_data/prompts.py turns the qualified questions into prompt files.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

from router_data.files import LABELS, OUT, ROWS, read, write

SCORES = OUT / "scores.jsonl"
MIN_TOTAL, MIN_SITUATION = 12, 4
# Sources with real design decisions. The others (Server Fault, Stack Overflow, DevOps) are mostly how-to questions:
# fine for the router, poor for answers.
ANSWER_SOURCES = {"performance": {"old", "software_engineering", "softwareengineering", "dba"},
                  "security": {"old", "software_engineering", "security"}}
POINTS = ("situation", "detail", "tradeoff")
# Changing SYSTEM would mix two ways of scoring in scores.jsonl: move that file away first.
SYSTEM = """You rate ONE system-design item (a developer's question, or the context of a team's architecture decision
record) as a training prompt: would a strong engineer's answer to it show good system-design habits?
Score each point 1-5 (5 = best):
- situation: a specific system of the asker's own (what it does, who uses it), not a general or hypothetical question.
- detail: enough facts to reason with - scale, load, data size, constraints, existing parts, what already failed.
- tradeoff: a real choice between two or more reasonable designs, where the right answer depends on the details.
For architecture decision records, judge only the Context, as if it were the question (ignore the Decision)."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": [*POINTS, "reason"],
          "properties": {**{p: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for p in POINTS}, "reason": {"type": "string"}}}


def clear_rows() -> list[dict]:
    """The collected questions worth an answer: a clear label, from a source of that group's ANSWER_SOURCES.

    Rows of rows.jsonl, in its order, each with its "group". score, write_answers and eval_answers all pick from these.
    """
    verdict = {r["id"]: r for r in read(LABELS)}
    return [{**r, "group": verdict[r["id"]]["group"]} for r in read(ROWS)
            if r["id"] in verdict and verdict[r["id"]]["clear"] and r["source"] in ANSWER_SOURCES[verdict[r["id"]]["group"]]]


def candidates(per_group: int) -> list[dict]:
    rows = clear_rows()
    random.Random(3).shuffle(rows)
    picked = []
    for group in ANSWER_SOURCES:
        picked += [r for r in rows if r["group"] == group][:per_group]
    return picked


def good(score: dict) -> bool:
    return score["total"] >= MIN_TOTAL and score["situation"] >= MIN_SITUATION


async def rate(rows: list[dict]) -> list[dict]:
    from anthropic import AsyncAnthropic

    from mosv.checks import MODEL, load_api_key
    client, gate = AsyncAnthropic(api_key=load_api_key(), max_retries=8, timeout=60), asyncio.Semaphore(48)

    async def one(r: dict) -> dict:
        async with gate:
            try:
                m = await client.messages.create(model=MODEL, max_tokens=2000, thinking={"type": "adaptive"}, system=SYSTEM,
                                                 output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                                                 messages=[{"role": "user", "content": f"<item>\n{r['prompt']}\n</item>"}])
                s = json.loads(next(b.text for b in m.content if b.type == "text"))
                return {"id": r["id"], **{p: s[p] for p in POINTS}, "total": sum(s[p] for p in POINTS)}
            except Exception as error:  # noqa: BLE001 - a rerun scores only what is missing
                return {"id": r["id"], "error": repr(error)[:200]}

    return await asyncio.gather(*(one(r) for r in rows))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-group", type=int, default=1200)
    args = p.parse_args(argv)
    picked = candidates(args.per_group)
    if not picked:
        raise SystemExit("no clearly labeled questions: run python -m router_data.collect and router_data.label first")
    have = {r["id"]: r for r in read(SCORES)}
    todo = [r for r in picked if r["id"] not in have]
    new = asyncio.run(rate(todo)) if todo else []
    write(SCORES, [*have.values(), *(r for r in new if "error" not in r)])
    scores = {r["id"]: r for r in read(SCORES)}
    print(f"scored {len(new)} new, {sum('error' in r for r in new)} failed; qualified per group:",
          {g: sum(good(scores[r["id"]]) for r in picked if r["group"] == g and r["id"] in scores) for g in ANSWER_SOURCES})


if __name__ == "__main__":
    main()
