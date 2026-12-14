"""Before training: do a topic's rules make the base model's answers better, or only different?

    python -m mosv.gate --prompts prompts.jsonl --out data/gate              # 40 prompts per topic
    python -m mosv.gate --prompts prompts.jsonl --out data/gate --per-topic 60 --card Vulkan0

On some of your TRAINING prompts the base model answers twice: plain, and told the topic's rules. Claude Haiku judges
both with the topic's questions. A topic passes when the told answers show the habits clearly more often (HABIT_GAIN)
and pass the guard about as often as the plain ones (GUARD_DROP at most). `mosv.make_answers --check` runs this gate
first and writes no training answers for a topic that fails.

Why it decides: the experts learn to give the told answers, and they do. On the same 286 test prompts Qwen3-4B's told
answers passed the guard 225 times and the trained model's 227 (plain: 206), topic by topic within a few answers. So
what the rules cost, the trained model costs. Keeping only told answers that pass the guard does not help: the model
learns the style and uses it on every prompt.

Prompts of different kinds must be gated apart. Give each prompt a "group" (its source, or its form) and a topic also
fails when one group loses the guard. Measured on Gemma 4 12B emails: the rules helped on real-user requests (guard 11
-> 13 of 19) and hurt on a fixed template (20 -> 18 of 21; 80 of 100 told template emails passed, 42 of 43 plain
ones). Mixed, the guard looked unchanged (78 % -> 78 %), the topic passed, and the trained model then lost the guard on
a test made of template prompts only (42 -> 34 of 43).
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
GROUP_LOSS = 2      # a group of prompts loses the guard when it also passes it on at least this many fewer answers


def verdict(plain: list[dict], told: list[dict]) -> dict:
    """The numbers of one set of prompts from the verdicts of its plain and told answers ({check: passed} each), and
    whether it passes: the habits rise by HABIT_GAIN and the guard falls by GUARD_DROP at most."""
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


def loses_guard(entry: dict) -> bool:
    """True when this group of prompts passes the guard clearly less often told than plain: by more than GUARD_DROP and
    on at least GROUP_LOSS answers (one flipped verdict in a small group is not a loss)."""
    fall = entry["guard_plain"] - entry["guard_told"]
    return fall > GUARD_DROP + 1e-9 and round(fall * entry["prompts"]) >= GROUP_LOSS


def topic_verdict(rows: list[dict], passed: dict) -> dict:
    """One topic: its numbers over all prompts and, when the prompts carry a "group", per group. It passes when the
    whole passes and no group loses the guard: a rule set that helps one kind of prompt can hurt another, and the
    average hides it."""
    pair = lambda some: ([passed[f"{r['id']}:plain"] for r in some], [passed[f"{r['id']}:told"] for r in some])  # noqa: E731
    entry = verdict(*pair(rows))
    groups = {g: verdict(*pair([r for r in rows if r.get("group") == g])) for g in sorted({r["group"] for r in rows if r.get("group")})}
    lost = [g for g, e in groups.items() if loses_guard(e)]
    if groups:
        entry["groups"] = {g: {k: v for k, v in e.items() if k != "passes"} | {"loses_guard": g in lost} for g, e in groups.items()}
    entry["passes"] = entry["passes"] and not lost
    return entry


def sample(rows: list[dict], per_topic: int, seed: int = 0) -> list[dict]:
    """Up to `per_topic` prompts of each topic, the same ones on every run."""
    pick = random.Random(seed)
    return [r for topic in sorted({r["topic"] for r in rows})
            for r in pick.sample([x for x in rows if x["topic"] == topic], min(per_topic, sum(x["topic"] == topic for x in rows)))]


def run(rows: list[dict], out: Path, card: str | None = None) -> dict:
    """Answer `rows` plain and told, judge both, print one line per topic, write `out`.json. Returns the report."""
    raw = out.with_suffix(".answers.jsonl")
    if failed := answers.record(rows, {"plain": 1, "told": 1}, TARGET.base_gguf, raw, card=card):
        raise SystemExit(f"{failed} answers failed: run again, it writes only the missing ones")
    wanted = {r["id"] for r in rows}
    written = [{**a, "id": f"{a['id']}:{a['variant']}"} for a in read_rows(raw) if a["id"] in wanted]
    passed = verdicts(written, out.with_suffix(".checks.jsonl"))
    report = {topic: topic_verdict([r for r in rows if r["topic"] == topic], passed) for topic in sorted({r["topic"] for r in rows})}
    for topic, e in report.items():
        print(f"{topic}: {'PASS' if e['passes'] else 'FAIL'}  habits {e['behavior_plain']} -> {e['behavior_told']}, "
              f"guard {e['guard_plain']} -> {e['guard_told']}  ({e['prompts']} prompts)")
        for group, g in e.get("groups", {}).items():
            print(f"    {group}: guard {g['guard_plain']} -> {g['guard_told']}  ({g['prompts']} prompts)" + ("  LOSES THE GUARD" if g["loses_guard"] else ""))
    out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prompts", type=Path, required=True,
                   help='training prompts, {topic, prompt} per line (never test prompts); an optional "group" names the kind of prompt')
    p.add_argument("--out", type=Path, required=True, help="start of the output file names")
    p.add_argument("--per-topic", type=int, default=40)
    p.add_argument("--card", help="write on this llama.cpp device only, e.g. Vulkan0")
    args = p.parse_args(argv)
    run(sample(load(args.prompts), args.per_topic), args.out, args.card)


if __name__ == "__main__":
    main()
