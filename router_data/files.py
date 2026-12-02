"""Where the pipeline's files are, and the helpers every step uses. All of it is under data_review/, which is not in git.

Downloaded sources, data_review/system_design_raw/ (RAW):
  dba/train.parquet                  DBA Stack Exchange questions                    fetch -> sources.dba
  security/security.7z, Posts.xml    Information Security Stack Exchange dump        fetch -> sources.security
  se_api/questions.json              Stack Exchange API questions of fetch.TAGS      fetch -> sources.stack_exchange_api
  stackexchange/questions.json       Software Engineering Stack Exchange questions   private -> sources.software_engineering, old_pool
  adr/train.jsonl, val.jsonl, test.jsonl   architecture decision records             private -> sources.old_pool
  sorted.jsonl                       an earlier Haiku pass: which old items to keep  private -> sources.old_pool
  wildchat/*.parquet                 WildChat conversations (see wildchat.py)        by hand -> wildchat
The pipeline's own files, data_review/router_data/ (OUT):
  rows.jsonl                         collect: {"id", "key", "source", "prompt"}, one per question
  labels.jsonl, labels.stamp         label: {"id", "group", "clear"}; the fingerprint of the groups they were made under
  train.jsonl, held.jsonl            build: {"label", "prompt", "answer", "source", "key"}, what the router trains on
  scores.jsonl                       score: {"id", "situation", "detail", "tradeoff", "total"}
  prompts_train.jsonl, prompts_test.jsonl   prompts: {"id", "topic", "prompt"}
  wildchat.jsonl                     wildchat: {"prompt", "key", "label"}
Private inputs that are not downloaded (a step says so when one is missing):
  data_review/v6/<topic>/train.jsonl, dev.jsonl, test.jsonl   one prompt set per topic, rows {"id", "prompt"} (TOPIC_DATA)
  data_review/router_v2/prompts.jsonl                         everyday prompts, rows {"label", "text", "split"} (EVERYDAY)
Per model, data_review/<model>/ (the folder of MOSV_MODEL):
  build/answers.jsonl                the model's own answers, read by build ({"topic", "prompt", "answer", "finish"})
  groups_answers.jsonl, groups_train.jsonl   write_answers: every answer written; the kept ones plus the debugging answers
  train.jsonl                        the model's saved training set: write_answers takes its debugging answers
  groups_eval/<tag>.jsonl            eval_answers
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_review" / "system_design_raw"   # downloaded sources
OUT = ROOT / "data_review" / "router_data"
ROWS, LABELS, STAMP = OUT / "rows.jsonl", OUT / "labels.jsonl", OUT / "labels.stamp"
TRAIN, HELD = OUT / "train.jsonl", OUT / "held.jsonl"
TOPIC_DATA = ROOT / "data_review" / "v6"                           # private: <topic>/train.jsonl, dev.jsonl, test.jsonl
EVERYDAY = ROOT / "data_review" / "router_v2" / "prompts.jsonl"    # private: everyday prompts, the "none" class


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sample(rows: list, count: int, seed: int, if_none: str) -> list:
    """`count` of the rows, the same ones on every run. Fewer rows than that: all of them. None: stop and say what to do."""
    if not rows:
        raise SystemExit(f"nothing to sample: {if_none}")
    if len(rows) < count:
        print(f"only {len(rows)} of the {count} asked for are there", flush=True)
    return random.Random(seed).sample(rows, min(count, len(rows)))


def key(text: str) -> str:
    """The same text gives the same key whatever its spacing or punctuation: used to drop repeats and to split."""
    return re.sub(r"\W+", "", text.lower())[:150]


def keys(prompt: str) -> set[str]:
    """Keys of a prompt with and without its first paragraph (a title)."""
    return {key(prompt), key(prompt.split("\n\n", 1)[-1])}


def row_id(text_key: str) -> str:
    return hashlib.sha256(text_key.encode()).hexdigest()[:24]


def is_held(text_key: str) -> bool:
    """About one prompt in ten is held out, always the same ones."""
    return zlib.crc32(text_key.encode()) % 10 == 0
