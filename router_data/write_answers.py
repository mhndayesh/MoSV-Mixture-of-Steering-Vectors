"""Step 5: the model writes answers for the locked groups, told the group's rules -> data_review/<model>/groups_train.jsonl.

    $env:MOSV_MODEL = "qwen4b"; python -m router_data.write_answers --per-group 100      # both cards, native Windows
Prompts: clearly labeled, not held out by the router, spread over the sources. An answer is kept if it finished by
itself and is not a loop. The debugging answers of the model's saved train.jsonl are added unchanged (locked).
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from itertools import zip_longest

from router_data.files import LABELS, ROWS, is_held, read, write
from router_data.groups import GROUPS

# Sources with real design decisions. The others (Server Fault, Stack Overflow, DevOps) are mostly how-to questions:
# fine for the router, poor for answers.
ANSWER_SOURCES = {"performance": {"old", "software_engineering", "softwareengineering", "dba"},
                  "security": {"old", "software_engineering", "security"}}


def pick(per_group: int) -> list[dict]:
    verdict = {r["id"]: r for r in read(LABELS)}
    pools = {g: defaultdict(list) for g in GROUPS}
    for r in read(ROWS):
        v = verdict.get(r["id"])
        if v and v["clear"] and not is_held(r["key"]) and r["source"] in ANSWER_SOURCES[v["group"]]:
            pools[v["group"]][r["source"]].append({"id": r["id"], "topic": v["group"], "prompt": r["prompt"]})
    chosen = []
    for sources in pools.values():
        for rows in sources.values():
            random.Random(11).shuffle(rows)
        turn = [r for turn in zip_longest(*(sources[s] for s in sorted(sources))) for r in turn if r]  # one per source, in turn
        chosen += turn[:per_group]
    return chosen


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-group", type=int, default=100)
    p.add_argument("--show", action="store_true", help="print what would be written and stop")
    p.add_argument("--card", help="Vulkan0 or Vulkan1: write on that card only")
    args = p.parse_args(argv)
    from v6_0_1.files import DATA
    from v6_0_1.model import TARGET

    rows = pick(args.per_group)
    if args.show:
        for r in random.Random(1).sample(rows, 12):
            print(r["topic"], "|", r["prompt"][:120].replace("\n", " "))
        return
    from v6_0_1 import answers
    out = DATA / "groups_answers.jsonl"
    failed = answers.record(rows, {"told": 1}, TARGET.base_gguf, out, card=args.card)
    if failed:
        raise SystemExit(f"{failed} answers failed: run again, it writes only the missing ones")
    wanted = {r["id"] for r in rows}
    kept = [{k: a[k] for k in ("id", "topic", "prompt", "answer")} for a in read(out) if a["id"] in wanted and a["finish"] == "stop"]
    kept += [{k: a[k] for k in ("id", "topic", "prompt", "answer")} for a in read(DATA / "train.jsonl") if a["topic"] == "debugging"]
    write(DATA / "groups_train.jsonl", kept)
    print({t: sum(r["topic"] == t for r in kept) for t in (*GROUPS, "debugging")}, f"-> {DATA / 'groups_train.jsonl'}")


if __name__ == "__main__":
    main()
