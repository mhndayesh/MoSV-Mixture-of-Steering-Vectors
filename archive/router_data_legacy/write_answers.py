"""Step 5: the model writes answers for the locked groups, told the group's rules -> data_review/<model>/groups_train.jsonl.

    $env:MOSV_MODEL = "qwen4b"; python -m router_data.write_answers --per-group 100
Needs llama-server and the cards of [writer] in mosv.toml. Prompts: clearly labeled, not held out by the router, spread
over the sources. An answer is kept if it finished by itself. The debugging answers of the model's saved train.jsonl
(data_review/<model>/train.jsonl, private) are added unchanged.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from itertools import zip_longest

from router_data.files import is_held, read, sample, write
from router_data.groups import GROUPS
from router_data.score import clear_rows


def pick(per_group: int) -> list[dict]:
    pools = {g: defaultdict(list) for g in GROUPS}
    for r in clear_rows():
        if not is_held(r["key"]):
            pools[r["group"]][r["source"]].append({"id": r["id"], "topic": r["group"], "prompt": r["prompt"]})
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
    p.add_argument("--card", help="a llama.cpp device name from [writer] cards in mosv.toml, e.g. Vulkan0: write on that card only")
    args = p.parse_args(argv)
    from mosv.files import DATA
    from mosv.model import TARGET

    rows = pick(args.per_group)
    if args.show:
        for r in sample(rows, 12, 1, "run python -m router_data.collect and router_data.label first"):
            print(r["topic"], "|", r["prompt"][:120].replace("\n", " "))
        return
    if not rows:
        raise SystemExit("no clearly labeled questions: run python -m router_data.collect and router_data.label first")
    from mosv import answers
    out = DATA / "groups_answers.jsonl"
    failed = answers.record(rows, {"told": 1}, TARGET.base_gguf, out, card=args.card)
    if failed:
        raise SystemExit(f"{failed} answers failed: run again, it writes only the missing ones")
    wanted = {r["id"] for r in rows}
    kept = [{k: a[k] for k in ("id", "topic", "prompt", "answer")} for a in read(out) if a["id"] in wanted and a["finish"] == "stop"]
    if not (DATA / "train.jsonl").exists():
        print(f"no debugging answers added: {DATA / 'train.jsonl'} not found (the model's saved training set, private)", flush=True)
    kept += [{k: a[k] for k in ("id", "topic", "prompt", "answer")} for a in read(DATA / "train.jsonl") if a["topic"] == "debugging"]
    write(DATA / "groups_train.jsonl", kept)
    print({t: sum(r["topic"] == t for r in kept) for t in (*GROUPS, "debugging")}, f"-> {DATA / 'groups_train.jsonl'}")


if __name__ == "__main__":
    main()
