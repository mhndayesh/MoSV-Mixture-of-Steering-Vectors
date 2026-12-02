"""Before training: do a topic's rules make the base model's answers better, or only different?

    python -m mosv.gate --prompts prompts.jsonl --out data/gate              # 40 prompts per topic
    python -m mosv.gate --prompts prompts.jsonl --out data/gate --per-topic 60 --card Vulkan0

On some of your TRAINING prompts the base model answers twice: plain, and told the topic's rules. Claude Haiku judges
both with the topic's questions. A topic passes when the told answers show the habits clearly more often (HABIT_GAIN) and pass the
guard about as often as the plain ones (GUARD_DROP at most). The experts learn the told answers, so what the rules cost here, the trained model
is likely to cost too. Measured on Gemma 4 12B, the same 40 training prompts: security guard 93 % plain, 85 % told;
explanation 75 % and 63 %. The gate does not catch everything: email's guard was the same plain and told (78 %),
yet the trained model's emails passed it less often than the base model's on the test.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mosv import answers, checks
from mosv.files import read_rows
from mosv.make_answers import load, verdicts
from mosv.model import TARGET

GUARD_DROP = 0.05   # told answers may pass the guard this much less often than plain ones (one prompt in twenty)
HABIT_GAIN = 0.10   # and must show the habits at least this much more often, or the rules teach nothing


def verdict(plain: list[dict], told: list[dict]) -> dict:
    """One topic's numbers from the verdicts of its plain and told answers ({check: passed} each), and whether it passes."""
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    exact, out = {}, {"prompts": len(plain)}
    for name, rows in (("plain", plain), ("told", told)):
        shares = [checks.shares(r) for r in rows]
        exact |= {f"behavior_{name}": mean([b for b, _ in shares]), f"guard_{name}": mean([g for _, g in shares])}
    out |= {k: round(v, 3) for k, v in exact.items()}
    # decided on the exact means with a hair of slack: a gain of exactly 0.10 passes (rounded numbers made 0.6875 - 0.5875 fail)
    out["passes"] = bool(exact["behavior_told"] - exact["behavior_plain"] >= HABIT_GAIN - 1e-9
                         and exact["guard_plain"] - exact["guard_told"] <= GUARD_DROP + 1e-9)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prompts", type=Path, required=True, help="training prompts, {topic, prompt} per line (never test prompts)")
    p.add_argument("--out", type=Path, required=True, help="start of the output file names")
    p.add_argument("--per-topic", type=int, default=40)
    p.add_argument("--card", help="write on this llama.cpp device only, e.g. Vulkan0")
    args = p.parse_args(argv)
    rows, pick = load(args.prompts), random.Random(0)
    rows = [r for topic in sorted({r["topic"] for r in rows})
            for r in pick.sample([x for x in rows if x["topic"] == topic], min(args.per_topic, sum(x["topic"] == topic for x in rows)))]
    raw = args.out.with_suffix(".answers.jsonl")
    if failed := answers.record(rows, {"plain": 1, "told": 1}, TARGET.base_gguf, raw, card=args.card):
        raise SystemExit(f"{failed} answers failed: run again, it writes only the missing ones")
    wanted = {r["id"] for r in rows}
    written = [{**a, "id": f"{a['id']}:{a['variant']}"} for a in read_rows(raw) if a["id"] in wanted]
    passed = verdicts(written, args.out.with_suffix(".checks.jsonl"))
    report = {}
    for topic in sorted({r["topic"] for r in rows}):
        ids = [r["id"] for r in rows if r["topic"] == topic]
        report[topic] = verdict([passed[f"{i}:plain"] for i in ids], [passed[f"{i}:told"] for i in ids])
        e = report[topic]
        print(f"{topic}: {'PASS' if e['passes'] else 'FAIL'}  habits {e['behavior_plain']} -> {e['behavior_told']}, "
              f"guard {e['guard_plain']} -> {e['guard_told']}  ({e['prompts']} prompts)")
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
