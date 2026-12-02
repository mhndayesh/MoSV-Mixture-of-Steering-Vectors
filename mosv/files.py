"""Where the chosen model's files are, and the two helpers that read and write JSON-lines files.

  data_review/<model>/   private working files: answers, check results, the training set. Not in git.
  checkpoints/<model>/   training runs: expert weights and logs. Not in git.
<model> is the model's tag (model.py). The built GGUF files go to the model's gguf_dir (mosv.toml).
"""

from __future__ import annotations

import json
from pathlib import Path

from mosv.model import TARGET  # the base model this process works on (MOSV_MODEL picks it; model.py)

DATA = TARGET.data          # private working files of this model
RUNS = TARGET.runs          # one folder per training run
GGUF_DIR = TARGET.gguf_dir  # built GGUF files (several GB each)
TAG = TARGET.tag            # the name of the model's folders under data_review/ and checkpoints/


def read_rows(path: Path) -> list[dict]:
    """All rows of a JSON-lines file. A missing file gives an empty list: that is simply a first run."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_row(path: Path, row: dict) -> None:
    """Add one row to a JSON-lines file. Callers append after every answer, so a stop never loses finished work."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
