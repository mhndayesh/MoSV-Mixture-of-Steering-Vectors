"""Step 3: join labels, debugging, everyday ("none") prompts and our own answers -> train.jsonl and held.jsonl.

    python -m router_data.build                                         # Qwen3-4B's answers
    python -m router_data.build --answers A.jsonl B.jsonl --out FOLDER  # another model's answers
Nothing is cut: the router training counts every class the same. One prompt in ten is held out; a prompt and all of its
answers are always on the same side. Rows: {"label", "prompt", "answer" (may be empty), "source", "key"}.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from router_data.collect import locked
from router_data.files import HELD, LABELS, OUT, ROOT, ROWS, TRAIN, is_held, key, keys, read, write
from router_data.groups import ALL_CLASSES, CLASSES, MORE_TOPICS

REVIEW = ROOT / "data_review"
ANSWERS = REVIEW / "qwen4b" / "build" / "answers.jsonl"  # Qwen's own answers, plain and told: the router must know answers too
NONE_TOPICS = {"none", "story", "teaching", "math_solving", "explanation", "professional_email"}
ALL = False  # --all-topics: the topics of MORE_TOPICS become classes of their own


def prompt_rows() -> list[dict]:
    group = {r["id"]: r["group"] for r in read(LABELS)}
    rows = [{"label": group[r["id"]], "prompt": r["prompt"], "source": r["source"], "key": r["key"]}
            for r in read(ROWS) if r["id"] in group]
    rows += [{"label": "debugging", "prompt": r["prompt"], "source": "bug_reports", "key": key(r["prompt"])}
             for r in read(REVIEW / "v6" / "debugging" / "train.jsonl")]
    for topic in MORE_TOPICS if ALL else ():  # prompts under 5 words are too short to show a topic
        rows += [{"label": topic, "prompt": r["prompt"], "source": topic, "key": key(r["prompt"])}
                 for r in read(REVIEW / "v6" / topic / "train.jsonl") if len(r["prompt"].split()) >= 5]
    # Real user requests (wildchat.py). Its security and performance labels are left out: in a spot check they were noisy
    # and included harmful requests, and those groups have plenty of checked data.
    rows += [{"label": r["label"], "prompt": r["prompt"], "source": "wildchat", "key": r["key"]} for r in read(OUT / "wildchat.jsonl")
             if ALL and r["label"] not in ("security", "performance")]
    rows += [{"label": "none", "prompt": r["text"], "source": "everyday", "key": key(r["text"])}
             for r in read(REVIEW / "router_v2" / "prompts.jsonl") if r["label"] == "none" and r["split"] != "test"]
    return rows


def answer_rows(prompts: list[dict], files: list[Path] = (ANSWERS,)) -> list[dict]:
    """Our finished answers. A system-design answer takes the label of its prompt; unknown prompts are left out."""
    by_key, rows = {r["key"]: r for r in prompts}, []
    for a in [a for f in files for a in read(f)]:
        if a.get("finish", "stop") != "stop":
            continue
        match = next((by_key[k] for k in sorted(keys(a["prompt"])) if k in by_key), None)
        label = a["topic"] if a["topic"] in (ALL_CLASSES if ALL else CLASSES) else "none" if a["topic"] in NONE_TOPICS else match and match["label"]
        if label:
            rows.append({"label": label, "prompt": a["prompt"], "answer": a["answer"], "source": "own_answers",
                         "key": match["key"] if match else key(a["prompt"])})
    return rows


def without_repeats(rows: list[dict], skip: set[str], by_answer: bool = False) -> list[dict]:
    seen, kept = set(), []
    for r in rows:
        mark = (r["key"], r["answer"][:200]) if by_answer else r["key"]
        if r["key"] not in skip and mark not in seen:
            seen.add(mark)
            kept.append({"answer": "", **r})
    return kept


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--answers", type=Path, nargs="+", default=[ANSWERS], help="jsonl files with topic, prompt, answer")
    p.add_argument("--out", type=Path, default=TRAIN.parent)
    p.add_argument("--all-topics", action="store_true", help="story, explanation, email and teaching as classes too")
    args = p.parse_args(argv)
    global ALL
    ALL = args.all_topics
    skip = locked()
    prompts = without_repeats(prompt_rows(), skip)
    rows = prompts + without_repeats([r for r in answer_rows(prompts, args.answers) if not keys(r["prompt"]) & skip], set(), by_answer=True)
    if unknown := {r["label"] for r in rows} - set(ALL_CLASSES if ALL else CLASSES):
        raise SystemExit(f"labels outside the locked classes: {unknown}")
    for path, held in ((args.out / TRAIN.name, False), (args.out / HELD.name, True)):
        part = [r for r in rows if is_held(r["key"]) == held]
        write(path, part)
        print(path.name, len(part), "prompts", dict(Counter(r["label"] for r in part if not r["answer"])),
              "answers", dict(Counter(r["label"] for r in part if r["answer"])))


if __name__ == "__main__":
    main()
