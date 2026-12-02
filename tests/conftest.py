"""The tests always run in the default setup, whatever your shell and the repo root hold.

Before any mosv import: MOSV_MODEL is unset, and MOSV_CONFIG and MOSV_TOPICS point into an empty temporary folder, so
your mosv.toml and topics.toml are not read. Only [tools] gguf_py is carried over (tests/test_packed.py needs gguf).
"""

import os
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = tempfile.TemporaryDirectory(prefix="mosv_tests_")  # removed when pytest exits


def gguf_py_line() -> str:
    """The [tools] gguf_py setting of your own mosv.toml as an absolute path, or nothing."""
    yours = Path(os.environ.get("MOSV_CONFIG", ROOT / "mosv.toml"))
    try:
        place = tomllib.loads(yours.read_text(encoding="utf-8")).get("tools", {}).get("gguf_py")
    except (OSError, tomllib.TOMLDecodeError):
        place = None
    return f"[tools]\ngguf_py = '{(ROOT / place).as_posix()}'\n" if place else ""


config = Path(FOLDER.name) / "mosv.toml"
config.write_text(gguf_py_line(), encoding="utf-8")
os.environ.pop("MOSV_MODEL", None)
os.environ["MOSV_CONFIG"] = str(config)
os.environ["MOSV_TOPICS"] = str(Path(FOLDER.name) / "topics.toml")  # no such file: no own topics
