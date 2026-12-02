"""The prompt files for the model's answers and for the final test, from the questions that qualified in score.py.

    python -m router_data.prompts --per-group 250 --test 40
Reads rows.jsonl, labels.jsonl and scores.jsonl; writes prompts_train.jsonl and prompts_test.jsonl in
data_review/router_data/ ({"id", "topic", "prompt"}). The test takes the design questions from the router's held-out
side, so neither the router nor the experts ever saw them. Debugging: the bug-report prompts of
data_review/v6/debugging/ (private; test: their dev split), none without those files.
"""

from __future__ import annotations

import argparse
import random

from router_data.files import OUT, ROWS, TOPIC_DATA, is_held, read, sample, write
from router_data.score import SCORES, candidates, good


def bug_reports(split: str) -> list[dict]:
    return [{"id": r["id"], "topic": "debugging", "prompt": r["prompt"]} for r in read(TOPIC_DATA / "debugging" / f"{split}.jsonl")]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-group", type=int, default=250)
    p.add_argument("--test", type=int, default=40)
    p.add_argument("--debugging", type=int, default=0, help="debugging prompts to write answers for (0: use answers you have)")
    args = p.parse_args(argv)
    scores = {r["id"]: r for r in read(SCORES)}
    keys = {r["id"]: r["key"] for r in read(ROWS)}
    train, test = [], []
    for row in candidates(10**9):
        if row["id"] in scores and good(scores[row["id"]]):
            (test if is_held(keys[row["id"]]) else train).append({"id": row["id"], "topic": row["group"], "prompt": row["prompt"]})
    if not train + test:
        raise SystemExit("no qualified questions: run python -m router_data.score first")
    pick = lambda rows, topic, n: [r for r in rows if r["topic"] == topic][:n]  # noqa: E731
    bugs = bug_reports("dev")
    random.Random(4).shuffle(bugs)
    train_rows = [*pick(train, "performance", args.per_group), *pick(train, "security", args.per_group)]
    if args.debugging:
        train_rows += sample(bug_reports("train"), args.debugging, 5, f"no bug reports in {TOPIC_DATA / 'debugging' / 'train.jsonl'} (private data)")
    test_rows = [*pick(test, "performance", args.test), *pick(test, "security", args.test), *bugs[:args.test]]
    write(OUT / "prompts_train.jsonl", train_rows)
    write(OUT / "prompts_test.jsonl", test_rows)
    for name, rows in (("train", train_rows), ("test", test_rows)):
        print(name, {t: sum(r["topic"] == t for r in rows) for t in ("debugging", "performance", "security")})


if __name__ == "__main__":
    main()
