"""Step 6: answers to prompts nobody trained on, to compare models: 40 held-out prompts per group and 40 debugging dev prompts.

    python -m router_data.eval_answers --card Vulkan0                              # the base model, on one card (the other can train)
    python -m router_data.eval_answers --model X.gguf --tag NAME                   # a trained model
Writes data_review/<model>/groups_eval/<tag>.jsonl. Plain prompts, no rules told. The debugging prompts are the first
of data_review/v6/debugging/dev.jsonl (private): without that file there are none.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from router_data.files import TOPIC_DATA, is_held, read, sample
from router_data.groups import GROUPS
from router_data.score import clear_rows


def prompts(per_topic: int) -> list[dict]:
    held, rows = [r for r in clear_rows() if is_held(r["key"])], []
    for group in GROUPS:
        pool = [r for r in held if r["group"] == group]
        rows += [{"id": r["id"], "topic": group, "prompt": r["prompt"]}
                 for r in sample(pool, per_topic, 4, f"no held-out {group} question: run python -m router_data.collect and router_data.label first")]
    dev = read(TOPIC_DATA / "debugging" / "dev.jsonl")[:per_topic]
    return rows + [{"id": r["id"], "topic": "debugging", "prompt": r["prompt"]} for r in dev]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, help="a GGUF; default: the base model")
    p.add_argument("--tag", default="base")
    p.add_argument("--per-topic", type=int, default=40)
    p.add_argument("--card", help="a llama.cpp device name from [writer] cards in mosv.toml, e.g. Vulkan0: write on that card only")
    args = p.parse_args(argv)
    from mosv import answers
    from mosv.files import DATA
    from mosv.model import TARGET
    out = DATA / "groups_eval" / f"{args.tag}.jsonl"
    failed = answers.record(prompts(args.per_topic), {"plain": 1}, args.model or TARGET.base_gguf, out, card=args.card)
    print(f"failed {failed} -> {out}")


if __name__ == "__main__":
    main()
