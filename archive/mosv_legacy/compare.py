"""Compare the base model with your model on prompts it was not trained on. Plain prompts: no rules are told.

    python -m mosv.compare --model my_model.gguf --prompts test.jsonl --out report            # answers side by side
    python -m mosv.compare --model my_model.gguf --prompts test.jsonl --out report --check    # plus yes/no checks (Claude Haiku)

Writes report.md (every answer) and report.json (numbers). test.jsonl: {"topic", "prompt"} per line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mosv import answers, checks
from mosv.behaviors import questions
from mosv.files import read_rows
from mosv.make_answers import load, verdicts
from mosv.model import TARGET


GUARD_FELL = 2  # answers: a topic's guard counts as fallen when the model passes it on this many fewer (and on 5 % fewer)


def numbers(rows: list[dict], text: dict, passed: dict | None) -> dict:
    """Per topic: prompts, mean tokens, cut-off answers and, when checked, behavior, guard and how often it got better."""
    report = {}
    mean = lambda values: round(sum(values) / max(len(values), 1), 3)  # noqa: E731
    for topic in sorted({r["topic"] for r in rows}):
        ids = [r["id"] for r in rows if r["topic"] == topic]
        entry = {"prompts": len(ids), # an answer stopped for looping has no token count: it is left out of the mean (it counts as cut off)
                 **{f"tokens_{k}": round(mean([text[k][i]["tokens"] for i in ids if text[k][i]["tokens"]])) for k in text},
                 **{f"cut_off_{k}": sum(text[k][i]["finish"] != "stop" for i in ids) for k in text}}
        if passed:
            share = {k: [checks.shares(passed[k][i]) for i in ids] for k in text}
            entry |= {f"behavior_{k}": mean([b for b, _ in share[k]]) for k in text} | {f"guard_{k}": mean([g for _, g in share[k]]) for k in text}
            pairs = [(new[0], base[0]) for new, base in zip(share["mosv"], share["base"])]
            entry |= {"better": sum(n > b for n, b in pairs), "worse": sum(n < b for n, b in pairs), "same": sum(n == b for n, b in pairs)}
            entry["checks"] = {q: {k: mean([passed[k][i][q] for i in ids]) for k in text} for q in questions(topic)}
            # the model passes the guard on clearly fewer answers than the base model: a loss beyond one or two flipped verdicts
            lost = sum(g for _, g in share["base"]) - sum(g for _, g in share["mosv"])
            entry["guard_fell"] = bool(lost >= max(GUARD_FELL, 0.05 * len(ids)))
        report[topic] = entry
    return report


def page(rows: list[dict], text: dict) -> str:
    parts = ["# Base and MoSV answers\n"]
    for r in rows:
        parts.append(f"## {r['topic']}\n\n**Prompt:** {r['prompt']}\n\n### Base\n\n{text['base'][r['id']]['answer']}\n\n"
                     f"### MoSV\n\n{text['mosv'][r['id']]['answer']}\n\n---\n")
    return "\n".join(parts)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, required=True, help="the GGUF made by mosv.build")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="start of the report's file names")
    p.add_argument("--check", action="store_true", help="judge the answers with the topics' yes/no questions (Claude Haiku)")
    p.add_argument("--card", help="write on this llama.cpp device only, e.g. Vulkan0 (the other card can train meanwhile)")
    args = p.parse_args(argv)
    rows, name = load(args.prompts, need_rules=args.check), lambda kind: Path(f"{args.out}.{kind}")  # noqa: E731
    models, text, passed = {"base": TARGET.base_gguf, "mosv": args.model}, {}, {}
    for kind, gguf in models.items():
        if failed := answers.record(rows, {"plain": 1}, gguf, name(f"{kind}.jsonl"), card=args.card):
            raise SystemExit(f"{failed} answers failed: run again, it writes only the missing ones")
        text[kind] = {a["id"]: a for a in read_rows(name(f"{kind}.jsonl"))}
        if args.check:
            passed[kind] = verdicts([text[kind][r["id"]] for r in rows], name(f"{kind}_checks.jsonl"))
    report = numbers(rows, text, passed or None)
    name("json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    name("md").write_text(page(rows, text), encoding="utf-8")
    for topic, e in report.items():
        line = f"{topic}: {e['prompts']} prompts, tokens {e['tokens_base']} -> {e['tokens_mosv']}, cut off {e['cut_off_base']} -> {e['cut_off_mosv']}"
        print(line + (f", behavior {e['behavior_base']} -> {e['behavior_mosv']}, guard {e['guard_base']} -> {e['guard_mosv']}, "
                      f"better {e['better']} worse {e['worse']} same {e['same']}" if passed else ""))
        if e.get("guard_fell"):
            print(f"  GUARD FELL on {topic}: the model's answers pass the guard less often than the base model's. The experts copy the "
                  "answers written under the rules, so check the rules: python -m mosv.gate, on prompts like these.")
    print(f"-> {name('md')}, {name('json')}")


if __name__ == "__main__":
    main()
