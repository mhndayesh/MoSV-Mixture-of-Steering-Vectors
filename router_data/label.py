"""Step 2: Haiku puts each collected question into one group -> labels.jsonl. A rerun labels only what is missing.

    python -m router_data.label --limit 30     # look at 30 first (nothing is saved)
    python -m router_data.label                # all that have no label yet (24,152 of 24,175 labeled: 17 min, $2.78)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from router_data.files import LABELS, ROWS, STAMP, read, sample
from router_data.groups import SCHEMA, SYSTEM, fingerprint

CONCURRENCY = 64
# Claude Haiku 5.5 prices in dollars per token. Used only for the cost printed at the end of a run: they change nothing else.
INPUT_PRICE, OUTPUT_PRICE = 0.10e-6, 0.50e-6


def request(row: dict) -> dict:
    from mosv.checks import MODEL
    return {"model": MODEL, "max_tokens": 2000, "thinking": {"type": "adaptive"}, "system": SYSTEM,
            "messages": [{"role": "user", "content": f"<item>\n{row['prompt']}\n</item>"}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}}


def check_stamp() -> None:
    """Labels made under another definition of the groups must not be mixed with new ones."""
    if LABELS.exists() and (not STAMP.exists() or STAMP.read_text().strip() != fingerprint()):
        raise SystemExit(f"{LABELS} was made under different groups (router_data/groups.py changed): move it away and label again")
    STAMP.parent.mkdir(parents=True, exist_ok=True)
    STAMP.write_text(fingerprint())


async def label(rows: list[dict], save: bool) -> None:
    from anthropic import AsyncAnthropic

    from mosv.checks import load_api_key
    client, todo = AsyncAnthropic(api_key=load_api_key(), max_retries=8, timeout=60), list(rows)
    done, failed, cost, start = 0, 0, 0.0, time.time()

    async def worker() -> None:
        nonlocal done, failed, cost
        while todo:
            row = todo.pop()
            try:
                m = await client.messages.create(**request(row))
                verdict = json.loads(next(b.text for b in m.content if b.type == "text"))
            except Exception as error:  # noqa: BLE001 - one failed call must not stop the run; a rerun retries it
                failed += 1
                print(f"failed {row['id']}: {type(error).__name__}", flush=True)
                continue
            done, cost = done + 1, cost + m.usage.input_tokens * INPUT_PRICE + m.usage.output_tokens * OUTPUT_PRICE
            if save:
                with LABELS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": row["id"], **verdict}) + "\n")
            else:
                print(verdict["group"], "|", row["source"], "|", row["prompt"][:100].replace("\n", " "))
            if done % 1000 == 0:
                print(f"{done} labeled, {round(time.time() - start)} s", flush=True)

    await asyncio.gather(*[worker() for _ in range(CONCURRENCY)])
    print(f"labeled {done}, failed {failed}, ${cost:.2f}, {round(time.time() - start)} s")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, help="label and print this many, save nothing")
    args = p.parse_args(argv)
    rows = read(ROWS)
    if not rows:
        raise SystemExit(f"no questions in {ROWS}: run python -m router_data.collect first")
    if args.limit:
        asyncio.run(label(sample(rows, args.limit, 5, "run python -m router_data.collect first"), save=False))
        return
    check_stamp()
    have = {r["id"] for r in read(LABELS)}
    asyncio.run(label([r for r in rows if r["id"] not in have], save=True))


if __name__ == "__main__":
    main()
