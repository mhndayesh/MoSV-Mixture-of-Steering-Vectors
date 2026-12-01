"""Give every sorted system-design item one main branch (and an optional second one) with Claude Haiku.

BRANCHES below is the one place that defines the branches locked by the owner on 2026-12-01
(docs/SYSTEM_DESIGN_BRANCHES.md). The labeler sees what the model will see as the prompt: for decision records only the
Context, because their titles and decisions give the answer away. One call per item, 24 at once; a rerun skips items
already labeled.

    python reports/label_design_branches.py --limit 40      # pilot
    python reports/label_design_branches.py                 # all -> data_review/system_design_raw/branches.jsonl
    python reports/label_design_branches.py --repeat 200    # label 200 again -> branches_repeat.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

from sort_design_data import CONCURRENCY, KEY_FILE, MODEL, RAW, items

OUT = RAW / "branches.jsonl"
REPEAT = RAW / "branches_repeat.jsonl"
BRANCHES = {
    "databases": "Choosing or structuring storage: schema, data model, indexing, partitioning, sharding, data migration.",
    "security": "Login, permissions, secrets, encryption, tenant separation: who may do or see what, and protection from abuse.",
    "performance": "Latency, load, throughput, caching, capacity, scaling out: making it fast enough or big enough.",
    "reliability_events": "Queues, events, sagas, consistency between parts, retries, duplicates, failover, crashes.",
    "services_apis": "Service boundaries, splitting or joining systems, API shape and versioning, integration between systems.",
    "cloud_ops": "Deployment, infrastructure, hosting, rollout and rollback, monitoring, running cost.",
    "general": "None of the above is the main decision: overall structure, frontend, mobile, data pipelines, or other.",
}
NO_SECOND = "none"
SYSTEM = """You label ONE system-design question by the decision it asks for.

Branches:
{branches}

- main: the branch of the central decision the asker must make. Judge by the decision, not by words that appear:
  a question that mentions a database but asks where to split two services is services_apis.
- second: another branch that a good answer must also treat in depth, or "none". Never repeat main.""".format(
    branches="\n".join(f"- {name}: {text}" for name, text in BRANCHES.items()))
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["main", "second"],
          "properties": {"main": {"type": "string", "enum": list(BRANCHES)},
                         "second": {"type": "string", "enum": [*BRANCHES, NO_SECOND]}}}


def prompt_text(item: dict) -> str:
    """The item as the model would see it: decision records lose their title and their decision."""
    if item["source"] == "adr":
        return item["text"].split("\n\nDecision:\n")[0]
    return f"Title: {item['title']}\n\n{item['text']}"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def labeled(path: Path) -> dict[str, dict]:
    """Successful labels by item id (failed calls are left out, so a rerun retries them)."""
    return {r["id"]: r for r in rows(path) if "main" in r}


def shuffled(found: list[dict]) -> list[dict]:
    """A fixed order that mixes sources, so a pilot or repeat sample is not just the first file."""
    return sorted(found, key=lambda it: hashlib.sha256(it["id"].encode()).hexdigest())


async def label_one(client, gate, item: dict) -> dict:
    async with gate:
        try:
            m = await client.messages.create(
                model=MODEL, max_tokens=4000, thinking={"type": "adaptive"}, system=SYSTEM,
                messages=[{"role": "user", "content": f"<item>\n{prompt_text(item)}\n</item>"}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
            verdict = json.loads(next(b.text for b in m.content if b.type == "text"))
            return {"id": item["id"], "source": item["source"], **verdict,
                    "tokens": [m.usage.input_tokens, m.usage.output_tokens]}
        except Exception as e:  # noqa: BLE001 - saved in the row and counted; a rerun retries it
            return {"id": item["id"], "source": item["source"], "error": repr(e)[:300]}


async def label(todo: list[dict], out: Path) -> None:
    from anthropic import AsyncAnthropic
    key = re.search(r"sk-ant-[A-Za-z0-9_\-]+", KEY_FILE.read_text(encoding="utf-8-sig", errors="ignore")).group(0)
    client, gate, failed = AsyncAnthropic(api_key=key, max_retries=6, timeout=300), asyncio.Semaphore(CONCURRENCY), 0
    with out.open("a", encoding="utf-8") as f:
        for n, done in enumerate(asyncio.as_completed([label_one(client, gate, it) for it in todo]), 1):
            row = await done
            failed += "error" in row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 500 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    print(f"labeled {len(todo) - failed}, failed {failed} -> {out}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, help="label only this many items (pilot)")
    p.add_argument("--repeat", type=int, help="label this many already labeled items a second time")
    args = p.parse_args(argv)
    suitable = {r["id"] for r in rows(RAW / "sorted.jsonl") if r.get("suitable")}
    found = shuffled([it for it in items() if it["id"] in suitable])
    first, out = labeled(OUT), OUT
    if args.repeat:
        out, again = REPEAT, labeled(REPEAT)
        todo = [it for it in found if it["id"] in first][:args.repeat]
        todo = [it for it in todo if it["id"] not in again]
    else:
        todo = [it for it in found if it["id"] not in first][:args.limit]
    print(f"{len(found)} items, {len(first)} already labeled, {len(todo)} to go", flush=True)
    asyncio.run(label(todo, out))


if __name__ == "__main__":
    main()
