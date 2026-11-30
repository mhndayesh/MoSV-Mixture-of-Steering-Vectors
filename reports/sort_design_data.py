"""Sort candidate system-design data with Claude Haiku: keep only items that are a real system-design situation.

Inputs (data_review/system_design_raw/, see its README): Stack Exchange questions with system tags, and the ADRs.
One Haiku call per item (strict JSON), 24 at once. Resumes: items already in the output are skipped.

    python reports/sort_design_data.py            # -> data_review/system_design_raw/sorted.jsonl
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data_review" / "system_design_raw"
OUT = RAW / "sorted.jsonl"
MODEL = "claude-haiku-5-5"
KEY_FILE = Path("C:/projects/api/claude.txt")
CONCURRENCY = 24
SYS_TAGS = re.compile(r"architect|microservice|scalab|distributed|event-sourcing|cqrs|message-queue|messaging|caching|"
                      r"load-balanc|high-availab|replication|sharding|cloud|event-driven|kafka|queue|system-design|fault-toler")
KINDS = ["system_design", "code_design", "tool_pick", "style_process", "concept_question", "too_little_context", "other"]
SYSTEM = """You sort items for a training set that teaches SYSTEM DESIGN habits. Read ONE item (a developer's question,
or a team's architecture decision record) and decide if it belongs.

suitable = true only if ALL three hold:
1. System level: how components, services, storage, queues, caches or APIs between systems are arranged; data flow,
   scaling, reliability, consistency, integration, deployment architecture, service boundaries, or an infrastructure
   choice with system-wide consequences.
2. A concrete situation with enough context (what the system does, its constraints, scale or problem) for a designer
   to weigh options.
3. It asks for, or records, a design decision (which approach, how to structure it, what trade-off), not only a definition.

Not suitable (pick the kind): code_design (classes, interfaces, patterns inside code, layering of one codebase's
folders), tool_pick (a library, framework or language chosen with no system-level consequence), style_process (coding
style, naming, tests, docs, team process, licensing), concept_question ("what is X", "X vs Y" with no situation of the
asker's own), too_little_context, other (homework, hardware, off topic)."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["suitable", "kind", "reason"],
          "properties": {"suitable": {"type": "boolean"}, "kind": {"type": "string", "enum": KINDS},
                         "reason": {"type": "string"}}}


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", text or "")).strip()


def items() -> list[dict]:
    qs = json.loads((RAW / "stackexchange" / "questions.json").read_text(encoding="utf-8"))
    out = [{"id": f"se_{q['id']}", "source": "stackexchange", "title": q["title"],
            "text": plain(q["body"])[:3000], "score": q["score"]}
           for q in qs if any(SYS_TAGS.search(t) for t in q["tags"]) and q["score"] >= 2 and q["answers"] >= 1]
    for split in ("train", "val", "test"):
        for line in (RAW / "adr" / f"{split}.jsonl").open(encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                out.append({"id": f"adr_{a['PrimaryKey']}", "source": "adr", "split": split, "title": a["Title"],
                            "text": f"Context:\n{a['Context']}\n\nDecision:\n{a['Decision']}"[:3000]})
    return out


async def sort_one(client, gate, it: dict) -> dict:
    async with gate:
        try:
            m = await client.messages.create(
                model=MODEL, max_tokens=4000, thinking={"type": "adaptive"}, system=SYSTEM,
                messages=[{"role": "user", "content": f"<item source=\"{it['source']}\">\nTitle: {it['title']}\n\n{it['text']}\n</item>"}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
            verdict = json.loads(next(b.text for b in m.content if b.type == "text"))
            return {"id": it["id"], "source": it["source"], **verdict, "tokens": [m.usage.input_tokens, m.usage.output_tokens]}
        except Exception as e:  # noqa: BLE001 - logged in the row, rerun picks it up
            return {"id": it["id"], "source": it["source"], "error": repr(e)[:300]}


async def main() -> None:
    from anthropic import AsyncAnthropic
    done = {json.loads(l)["id"] for l in OUT.open(encoding="utf-8") if '"error"' not in l} if OUT.exists() else set()
    todo = [it for it in items() if it["id"] not in done]
    print(f"{len(done)} already sorted, {len(todo)} to go", flush=True)
    key = re.search(r"sk-ant-[A-Za-z0-9_\-]+", KEY_FILE.read_text(encoding="utf-8-sig", errors="ignore")).group(0)
    client, gate = AsyncAnthropic(api_key=key, max_retries=6, timeout=300), asyncio.Semaphore(CONCURRENCY)
    with OUT.open("a", encoding="utf-8") as f:
        for n, fut in enumerate(asyncio.as_completed([sort_one(client, gate, it) for it in todo]), 1):
            f.write(json.dumps(await fut, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                print(f"{n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
