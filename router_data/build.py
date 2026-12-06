"""Step 3: join labels, debugging, everyday ("none") prompts and our own answers -> train.jsonl and held.jsonl.

    python -m router_data.build                                         # Qwen3-4B's answers
    python -m router_data.build --answers A.jsonl B.jsonl --out FOLDER  # another model's answers
    python -m router_data.build --extra mine.jsonl                      # your own labeled texts, rows {"label", "prompt", optional "answer"}
Prompt tokens and answer tokens are balanced separately by router.fit_pieces (F-14). One prompt in ten is held out; a prompt and all of its
answers are always on the same side. Rows: {"label", "prompt", "answer" (may be empty), "source", "key"}.
The debugging and "none" prompts come from private files (router_data/files.py): a missing one is named in one line, and
--extra is how to give your own. Without any "none" row the build stops: a router needs prompts it must leave alone.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from router_data.collect import locked
from router_data.files import EVERYDAY, HELD, LABELS, OUT, ROOT, ROWS, TOPIC_DATA, TRAIN, is_held, key, keys, read, write
from router_data.groups import ALL_CLASSES, CLASSES, MORE_TOPICS

# Qwen3-4B's own answers, plain and told: the router must know answers too. The default whatever MOSV_MODEL is.
ANSWERS = ROOT / "data_review" / "qwen4b" / "build" / "answers.jsonl"
NONE_TOPICS = {"none", "story", "teaching", "math_solving", "explanation", "professional_email"}
ALL = False  # --all-topics: the topics of MORE_TOPICS become classes of their own
OWN = "private data; give your own with --extra FILE"


def optional(path: Path, adds: str) -> list[dict]:
    """The rows of an input that may be missing. A missing one is named in one line, with what it would have added."""
    if not path.exists():
        print(f"skipped {adds}: {path} not found", flush=True)
    return read(path)


def prompt_rows(extra: list[Path] = ()) -> list[dict]:
    group = {r["id"]: r["group"] for r in optional(LABELS, "the performance and security prompts (run python -m router_data.label first)")}
    rows = [{"label": group[r["id"]], "prompt": r["prompt"], "source": r["source"], "key": r["key"]}
            for r in read(ROWS) if r["id"] in group]
    rows += [{"label": "debugging", "prompt": r["prompt"], "source": "bug_reports", "key": key(r["prompt"])}
             for r in optional(TOPIC_DATA / "debugging" / "train.jsonl", f"the debugging prompts ({OWN})")]
    for topic in MORE_TOPICS if ALL else ():  # prompts under 5 words are too short to show a topic
        rows += [{"label": topic, "prompt": r["prompt"], "source": topic, "key": key(r["prompt"])}
                 for r in optional(TOPIC_DATA / topic / "train.jsonl", f"the {topic} prompts ({OWN})") if len(r["prompt"].split()) >= 5]
    if ALL:  # Real user requests (wildchat.py). Its security and performance labels are left out: in a spot check they
        # were noisy and included harmful requests, and those groups have plenty of checked data.
        rows += [{"label": r["label"], "prompt": r["prompt"], "source": "wildchat", "key": r["key"]}
                 for r in optional(OUT / "wildchat.jsonl", "the WildChat prompts (run python -m router_data.wildchat first)")
                 if r["label"] not in ("security", "performance")]
    rows += [{"label": "none", "prompt": r["text"], "source": "everyday", "key": key(r["text"])}
             for r in optional(EVERYDAY, f'the everyday "none" prompts ({OWN})') if r["label"] == "none" and r["split"] != "test"]
    for path in extra:
        if not path.exists():
            raise SystemExit(f"--extra {path}: not found")
        rows += [{"label": r["label"], "prompt": r["prompt"], "source": "extra", "key": key(r["prompt"]),
                  **({"answer": r["answer"]} if r.get("answer") else {})} for r in read(path)]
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
    p.add_argument("--answers", type=Path, nargs="+",
                   help='jsonl files with "topic", "prompt", "answer". Default: Qwen3-4B\'s answers, '
                        "data_review/qwen4b/build/answers.jsonl, whatever MOSV_MODEL is: for another model, name its files")
    p.add_argument("--extra", type=Path, nargs="+", default=[],
                   help='jsonl files of your own texts, rows {"label", "prompt"} (with optional "answer", e.g. answered everyday "none" controls)')
    p.add_argument("--out", type=Path, default=TRAIN.parent, help="folder for train.jsonl and held.jsonl (default: data_review/router_data)")
    p.add_argument("--all-topics", action="store_true", help="story, explanation, email and teaching as classes too")
    args = p.parse_args(argv)
    global ALL
    ALL = args.all_topics
    if gone := [f for f in args.answers or () if not f.exists()]:
        raise SystemExit(f"--answers {gone[0]}: not found")
    if not args.answers and not ANSWERS.exists():
        print(f"skipped the model's own answers, the router trains on prompts only: {ANSWERS} not found (--answers FILE names yours)", flush=True)
    skip = locked()
    prompts = without_repeats(prompt_rows(args.extra), skip)
    rows = prompts + without_repeats([r for r in answer_rows(prompts, args.answers or [ANSWERS]) if not keys(r["prompt"]) & skip], set(), by_answer=True)
    if unknown := {r["label"] for r in rows} - set(ALL_CLASSES if ALL else CLASSES):
        raise SystemExit(f"labels outside the locked classes: {unknown}")
    if not any(r["label"] == "none" for r in rows):
        raise SystemExit('no "none" rows: a router needs prompts it must leave alone. Give everyday requests of any kind with '
                         '--extra FILE, a jsonl file with rows {"label": "none", "prompt": "..."}')
    for path, held in ((args.out / TRAIN.name, False), (args.out / HELD.name, True)):
        part = [r for r in rows if is_held(r["key"]) == held]
        write(path, part)
        print(path.name, len(part), "prompts", dict(Counter(r["label"] for r in part if not r["answer"])),
              "answers", dict(Counter(r["label"] for r in part if r["answer"])))


if __name__ == "__main__":
    main()
