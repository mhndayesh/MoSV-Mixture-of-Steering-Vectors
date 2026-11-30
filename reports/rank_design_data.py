"""Strict second pass: score every item the first pass kept (sorted.jsonl, suitable=true) 1-5 on three points, so only
the best become training prompts. One Haiku call per item, 24 at once, resumes.

    python reports/rank_design_data.py            # -> data_review/system_design_raw/ranked.jsonl
"""

from __future__ import annotations

import asyncio
import json

from sort_design_data import CONCURRENCY, KEY_FILE, MODEL, RAW, items

OUT = RAW / "ranked.jsonl"
POINTS = ("situation", "detail", "tradeoff")
SYSTEM = """You rate ONE system-design item (a developer's question, or the context of a team's architecture decision
record) as a training prompt: would a strong engineer's answer to it show good system-design habits?
Score each point 1-5 (5 = best):
- situation: a specific system of the asker's own (what it does, who uses it), not a general or hypothetical question.
- detail: enough facts to reason with - scale, load, data size, constraints, existing parts, what already failed.
- tradeoff: a real choice between two or more reasonable designs, where the right answer depends on the details.
For architecture decision records, judge only the Context, as if it were the question (ignore the Decision)."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": [*POINTS, "reason"],
          "properties": {**{p: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for p in POINTS}, "reason": {"type": "string"}}}


async def rank_one(client, gate, it: dict) -> dict:
    async with gate:
        try:
            m = await client.messages.create(
                model=MODEL, max_tokens=4000, thinking={"type": "adaptive"}, system=SYSTEM,
                messages=[{"role": "user", "content": f"<item source=\"{it['source']}\">\nTitle: {it['title']}\n\n{it['text']}\n</item>"}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
            s = json.loads(next(b.text for b in m.content if b.type == "text"))
            return {"id": it["id"], "source": it["source"], **s, "total": sum(s[p] for p in POINTS),
                    "tokens": [m.usage.input_tokens, m.usage.output_tokens]}
        except Exception as e:  # noqa: BLE001 - logged in the row, rerun picks it up
            return {"id": it["id"], "source": it["source"], "error": repr(e)[:300]}


async def main() -> None:
    import re

    from anthropic import AsyncAnthropic
    kept = {json.loads(l)["id"] for l in (RAW / "sorted.jsonl").open(encoding="utf-8") if '"suitable": true' in l}
    done = {json.loads(l)["id"] for l in OUT.open(encoding="utf-8") if '"error"' not in l} if OUT.exists() else set()
    todo = [it for it in items() if it["id"] in kept and it["id"] not in done]
    print(f"{len(kept)} kept by pass 1, {len(done)} ranked, {len(todo)} to go", flush=True)
    key = re.search(r"sk-ant-[A-Za-z0-9_\-]+", KEY_FILE.read_text(encoding="utf-8-sig", errors="ignore")).group(0)
    client, gate = AsyncAnthropic(api_key=key, max_retries=6, timeout=300), asyncio.Semaphore(CONCURRENCY)
    with OUT.open("a", encoding="utf-8") as f:
        for n, fut in enumerate(asyncio.as_completed([rank_one(client, gate, it) for it in todo]), 1):
            f.write(json.dumps(await fut, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                print(f"{n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
