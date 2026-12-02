"""Step 2b: keep only real design questions for training answers: Haiku scores each candidate 1-5 on three points.

    python -m router_data.score --per-group 1200        # clearly labeled candidates of each group, train and held-out
A question qualifies with a specific situation of the asker's own (4+) and 12 of 15 points in all. Plain how-to and
definition questions fit no habit, so a model told the rules cannot show them, and the expert learns them weakly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

from router_data.files import LABELS, OUT, ROWS, read, write

SCORES = OUT / "scores.jsonl"
MIN_TOTAL, MIN_SITUATION = 12, 4
# Sources with real design decisions; the others (Server Fault, Stack Overflow, DevOps) are mostly how-to questions.
SOURCES = {"performance": {"old", "software_engineering", "softwareengineering", "dba"},
           "security": {"old", "software_engineering", "security"}}


def candidates(per_group: int) -> list[dict]:
    verdict = {r["id"]: r for r in read(LABELS)}
    rows = [r for r in read(ROWS) if r["id"] in verdict and verdict[r["id"]]["clear"]
            and r["source"] in SOURCES[verdict[r["id"]]["group"]]]
    random.Random(3).shuffle(rows)
    picked = []
    for group in SOURCES:
        picked += [{**r, "group": group} for r in rows if verdict[r["id"]]["group"] == group][:per_group]
    return picked


def good(score: dict) -> bool:
    return score["total"] >= MIN_TOTAL and score["situation"] >= MIN_SITUATION


async def rate(rows: list[dict]) -> list[dict]:
    from anthropic import AsyncAnthropic
    from router_data.rank_design import POINTS, SCHEMA, SYSTEM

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
    have = {r["id"]: r for r in read(SCORES)}
    todo = [r for r in candidates(args.per_group) if r["id"] not in have]
    new = asyncio.run(rate(todo)) if todo else []
    write(SCORES, [*have.values(), *(r for r in new if "error" not in r)])
    scores = {r["id"]: r for r in read(SCORES)}
    print(f"scored {len(new)} new, {sum('error' in r for r in new)} failed; qualified per group:",
          {g: sum(good(scores[r["id"]]) for r in candidates(args.per_group) if r["group"] == g and r["id"] in scores) for g in SOURCES})


if __name__ == "__main__":
    main()
