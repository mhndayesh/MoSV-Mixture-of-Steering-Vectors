"""Where the pipeline's files are, and the helpers every step uses. All data is private: data_review/ is not in git."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_review" / "system_design_raw"   # downloaded sources
OUT = ROOT / "data_review" / "router_data"
ROWS, LABELS, STAMP = OUT / "rows.jsonl", OUT / "labels.jsonl", OUT / "labels.stamp"
TRAIN, HELD = OUT / "train.jsonl", OUT / "held.jsonl"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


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
