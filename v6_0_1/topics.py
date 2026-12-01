"""Your own topics, read from topics.toml in the repo root (MOSV_TOPICS = another file). Example: examples/topics.toml

[topics.NAME]
rules  = the habits, one "- ..." line each; told to the model when it writes training answers
checks = yes/no questions, yes = the habit is there
guards = yes/no questions that must not get worse (correct, on topic)
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from v6_0_1.config import ROOT

FILE = Path(os.environ.get("MOSV_TOPICS", ROOT / "topics.toml"))


def parse(text: str, taken: set[str] = frozenset()) -> dict[str, dict]:
    found = {}
    for name, t in tomllib.loads(text).get("topics", {}).items():
        missing = [k for k in ("rules", "checks", "guards") if not t.get(k)]
        if missing or name in taken or name == "none":
            raise SystemExit(f"topic {name!r}: " + (f"missing {', '.join(missing)}" if missing else "this name is taken"))
        found[name] = {"guide": t["rules"].strip(), "checks": list(t["checks"]), "guards": list(t["guards"])}
    return found


def own_topics(taken: set[str]) -> dict[str, dict]:
    return parse(FILE.read_text(encoding="utf-8"), taken) if FILE.exists() else {}
