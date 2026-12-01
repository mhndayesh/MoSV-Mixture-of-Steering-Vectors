"""Step 3: join labels, debugging, everyday ("none") prompts and our own answers -> train.jsonl and held.jsonl.

    python -m router_data.build
Nothing is cut: the router training counts every class the same. One prompt in ten is held out; a prompt and all of its
answers are always on the same side. Rows: {"label", "prompt", "answer" (may be empty), "source", "key"}.
"""

from __future__ import annotations

from collections import Counter

from router_data.collect import locked
from router_data.files import HELD, LABELS, ROOT, ROWS, TRAIN, is_held, key, keys, read, write
from router_data.groups import CLASSES

REVIEW = ROOT / "data_review"
ANSWERS = REVIEW / "qwen4b" / "build" / "answers.jsonl"  # Qwen's own answers, plain and told: the router must know answers too
NONE_TOPICS = {"none", "story", "teaching", "math_solving", "explanation", "professional_email"}


def prompt_rows() -> list[dict]:
    group = {r["id"]: r["group"] for r in read(LABELS)}
    rows = [{"label": group[r["id"]], "prompt": r["prompt"], "source": r["source"], "key": r["key"]}
            for r in read(ROWS) if r["id"] in group]
    rows += [{"label": "debugging", "prompt": r["prompt"], "source": "bug_reports", "key": key(r["prompt"])}
             for r in read(REVIEW / "v6" / "debugging" / "train.jsonl")]
    rows += [{"label": "none", "prompt": r["text"], "source": "everyday", "key": key(r["text"])}
             for r in read(REVIEW / "router_v2" / "prompts.jsonl") if r["label"] == "none" and r["split"] != "test"]
    return rows


def answer_rows(prompts: list[dict]) -> list[dict]:
    """Our finished answers. A system-design answer takes the label of its prompt; unknown prompts are left out."""
    by_key, rows = {r["key"]: r for r in prompts}, []
    for a in read(ANSWERS):
        if a["finish"] != "stop":
            continue
        match = next((by_key[k] for k in sorted(keys(a["prompt"])) if k in by_key), None)
        label = "debugging" if a["topic"] == "debugging" else "none" if a["topic"] in NONE_TOPICS else match and match["label"]
        if label:
            rows.append({"label": label, "prompt": a["prompt"], "answer": a["answer"], "source": "own_answers",
                         "key": match["key"] if match else key(a["prompt"])})
    return rows


def without_repeats(rows: list[dict], skip: set[str]) -> list[dict]:
    seen, kept = set(), []
    for r in rows:
        if r["key"] not in skip and r["key"] not in seen:
            seen.add(r["key"])
            kept.append({"answer": "", **r})
    return kept


def main() -> None:
    skip = locked()
    prompts = without_repeats(prompt_rows(), skip)
    rows = prompts + [r for r in answer_rows(prompts) if not keys(r["prompt"]) & skip]
    if unknown := {r["label"] for r in rows} - set(CLASSES):
        raise SystemExit(f"labels outside the locked classes: {unknown}")
    for path, held in ((TRAIN, False), (HELD, True)):
        part = [r for r in rows if is_held(r["key"]) == held]
        write(path, part)
        print(path.name, len(part), "prompts", dict(Counter(r["label"] for r in part if not r["answer"])),
              "answers", dict(Counter(r["label"] for r in part if r["answer"])))


if __name__ == "__main__":
    main()
