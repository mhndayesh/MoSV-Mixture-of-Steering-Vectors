"""This machine's settings (where models and tools are), read from mosv.toml in the repo root.

Copy mosv.example.toml to mosv.toml and edit it. The file is optional for the tests. MOSV_CONFIG = another file.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = Path(os.environ.get("MOSV_CONFIG", ROOT / "mosv.toml"))
CONFIG = tomllib.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


def path(section: str, key: str, default: str | Path) -> Path:
    """A path from the config; a relative one is relative to the repo root."""
    return ROOT / Path(CONFIG.get(section, {}).get(key, default))
