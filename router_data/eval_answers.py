"""Answers to prompts nobody trained on, to compare models: 40 held-out prompts per group and 40 debugging dev prompts.

    python -m router_data.eval_answers --card Vulkan0                              # the base model (can run while the other card trains)
    python -m router_data.eval_answers --model X.gguf --tag NAME                   # a trained model
Writes data_review/<model>/groups_eval/<tag>.jsonl. Plain prompts, no rules told.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from router_data.files import LABELS, ROOT, ROWS, is_held, read
from router_data.groups import GROUPS
from router_data.write_answers import ANSWER_SOURCES


def prompts(per_topic: int) -> list[dict]:
    verdict = {r["id"]: r for r in read(LABELS)}
    rows = []
    for group in GROUPS:
        pool = [r for r in read(ROWS) if is_held(r["key"]) and r["id"] in verdict and verdict[r["id"]]["clear"]
                and verdict[r["id"]]["group"] == group and r["source"] in ANSWER_SOURCES[group]]
        rows += [{"id": r["id"], "topic": group, "prompt": r["prompt"]} for r in random.Random(4).sample(pool, per_topic)]
    dev = read(ROOT / "data_review" / "v6" / "debugging" / "dev.jsonl")[:per_topic]
    return rows + [{"id": r["id"], "topic": "debugging", "prompt": r["prompt"]} for r in dev]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, help="a GGUF; default: the base model")
    p.add_argument("--tag", default="base")
    p.add_argument("--per-topic", type=int, default=40)
    p.add_argument("--card", help="Vulkan0 or Vulkan1: write on that card only")
    args = p.parse_args(argv)
    from v6_0_1 import answers
    from v6_0_1.files import DATA
    from v6_0_1.model import TARGET
    out = DATA / "groups_eval" / f"{args.tag}.jsonl"
    failed = answers.record(prompts(args.per_topic), {"plain": 1}, args.model or TARGET.base_gguf, out, card=args.card)
    print(f"failed {failed} -> {out}")


if __name__ == "__main__":
    main()
