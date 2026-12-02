"""Real user requests from WildChat (allenai/WildChat-1M, ODC-BY), sorted by Haiku into the router's classes.

Our topic data sets are often one template ("Teach X to a Primary N student"), so a router trained on them alone learns
the template, not the topic. WildChat is how people really ask. Download its parquet files into
data_review/system_design_raw/wildchat/ (part0.parquet, part1.parquet: about 120,000 conversations), then:

    python -m router_data.wildchat --limit 20000      # -> data_review/router_data/wildchat.jsonl ({"label", "prompt", "key"})
Kept: the first message of English, non-toxic conversations, 5 words to 3,000 characters, no repeats.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter

from router_data.files import OUT, RAW, key, read, write
from router_data.groups import ALL_CLASSES

LABELED = OUT / "wildchat.jsonl"
CLASSES = [c for c in ALL_CLASSES if c != "none"]
SYSTEM = """You sort ONE message a user sent to an AI assistant. Pick the single class of the main task, or "none".

- debugging: a bug or error the user wants explained or fixed (crashes, error messages, wrong behaviour)
- performance: designing software systems for speed, scale, data models, databases, APIs, services, queues
- security: who may access what, attacks, encryption, passwords, privacy; deployment, hosting, servers, monitoring
- story: write fiction: a story, a poem, a scene, a script, role-play
- explanation: explain why or how something works (science, history, everyday questions)
- professional_email: write or reply to an email, letter or formal message
- teaching: teach a learner or plan teaching: lessons, exercises or explanations for students of a level
- none: anything else (writing or fixing code without a bug, translation, chat, math answers, summaries, lists, advice)

Judge the task, not the words. A message asking for working code is "none" unless it is about a bug, a system design
or security."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["label"],
          "properties": {"label": {"type": "string", "enum": [*CLASSES, "none"]}}}


def prompts(limit: int) -> list[dict]:
    import pyarrow.parquet as pq
    seen, rows = set(), []
    for path in sorted((RAW / "wildchat").glob("*.parquet")):
        table = pq.read_table(path, columns=["conversation", "language", "toxic"]).to_pylist()
        for r in table:
            text = (r["conversation"][0]["content"] if r["conversation"] else "").strip()
            k = key(text)
            if r["language"] == "English" and not r["toxic"] and len(text.split()) >= 5 and len(text) <= 3000 and k not in seen:
                seen.add(k)
                rows.append({"prompt": text, "key": k})
    random.Random(8).shuffle(rows)
    return rows[:limit]


async def label(rows: list[dict]) -> list[dict]:
    from anthropic import AsyncAnthropic

    from mosv.checks import MODEL, load_api_key
    client, gate = AsyncAnthropic(api_key=load_api_key(), max_retries=8, timeout=60), asyncio.Semaphore(64)

    async def one(r: dict) -> dict:
        async with gate:
            try:
                m = await client.messages.create(model=MODEL, max_tokens=1000, system=SYSTEM,
                                                 output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                                                 messages=[{"role": "user", "content": f"<message>\n{r['prompt']}\n</message>"}])
                return {**r, "label": json.loads(next(b.text for b in m.content if b.type == "text"))["label"]}
            except Exception as error:  # noqa: BLE001 - a rerun labels only what is missing
                return {**r, "error": repr(error)[:150]}

    return await asyncio.gather(*(one(r) for r in rows))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=20000)
    args = p.parse_args(argv)
    have = {r["key"]: r for r in read(LABELED)}
    todo = [r for r in prompts(args.limit) if r["key"] not in have]
    print(f"{len(have)} labeled, {len(todo)} to do", flush=True)
    new = asyncio.run(label(todo)) if todo else []
    write(LABELED, [*have.values(), *(r for r in new if "label" in r)])
    print(f"failed {sum('error' in r for r in new)};", dict(Counter(r["label"] for r in read(LABELED))))


if __name__ == "__main__":
    main()
