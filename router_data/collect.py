"""Step 1: read every source, drop repeats and locked prompts -> data_review/router_data/rows.jsonl.

    python -m router_data.collect
"""

from __future__ import annotations

from collections import Counter

from router_data.files import ROOT, ROWS, key, keys, read, row_id, write
from router_data.sources import SOURCES


def locked() -> set[str]:
    """Keys of the dev and test prompts of every topic: they must never reach the router's data."""
    folder = ROOT / "data_review" / "v6"
    files = [*folder.glob("*/dev.jsonl"), *folder.glob("*/test.jsonl"), *folder.glob("test.jsonl")]
    return {k for path in files for r in read(path) for k in keys(r["prompt"])}


def main() -> None:
    skip, seen, rows, dropped = locked(), set(), [], Counter()
    for source in SOURCES:
        for q in source():
            text_key = key(q["text"].split("Context:\n")[-1])
            why = "locked" if text_key in skip else "repeat" if text_key in seen else ""
            if why:
                dropped[f"{q['source']} {why}"] += 1
                continue
            seen.add(text_key)
            prompt = f"{q['title']}\n\n{q['text']}" if q["title"] else q["text"]
            rows.append({"id": row_id(text_key), "key": text_key, "source": q["source"], "prompt": prompt})
    write(ROWS, rows)
    print(f"{len(rows)} questions {dict(Counter(r['source'] for r in rows))}\ndropped {dict(dropped)} -> {ROWS}")


if __name__ == "__main__":
    main()
