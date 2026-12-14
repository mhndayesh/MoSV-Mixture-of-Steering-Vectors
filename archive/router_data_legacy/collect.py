"""Step 1: read every source, drop repeats and locked prompts -> data_review/router_data/rows.jsonl.

    python -m router_data.collect
A source whose raw files are missing is skipped with one line (router_data/sources.py).
"""

from __future__ import annotations

import argparse
from collections import Counter

from router_data.files import ROWS, TOPIC_DATA, key, keys, read, row_id, write
from router_data.sources import SOURCES


def locked() -> set[str]:
    """Keys of the dev and test prompts of every topic: they must never reach the router's data.

    It knows one layout only: data_review/v6/<topic>/dev.jsonl and test.jsonl, and data_review/v6/test.jsonl, rows with
    a "prompt". Those files are private, so without them nothing is locked: put your own dev and test prompts there.
    """
    found = [*TOPIC_DATA.glob("*/dev.jsonl"), *TOPIC_DATA.glob("*/test.jsonl"), *TOPIC_DATA.glob("test.jsonl")]
    if not found:
        print(f"no dev or test prompts under {TOPIC_DATA}: no prompt is locked out", flush=True)
    return {k for path in found for r in read(path) for k in keys(r["prompt"])}


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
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
    if not rows:
        raise SystemExit("no questions: run python -m router_data.fetch first")
    write(ROWS, rows)
    print(f"{len(rows)} questions {dict(Counter(r['source'] for r in rows))}\ndropped {dict(dropped)} -> {ROWS}")


if __name__ == "__main__":
    main()
