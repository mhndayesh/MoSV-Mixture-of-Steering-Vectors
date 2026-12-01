"""Build the GGUF: the base model plus a trained router and experts. CPU only.

    python -m v6_0_1.build --run NAME                                   # the best checkpoint of the run
    python -m v6_0_1.build --run NAME --checkpoint steer_0050.pt --out my_model.gguf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v6_0_1.files import GGUF_DIR, RUNS


def best_checkpoint(run: str) -> Path:
    """The checkpoint with the lowest held-out loss, as the run's log says."""
    log = RUNS / run / "log.jsonl"
    done = [r for r in map(json.loads, log.open(encoding="utf-8")) if r["event"] == "done"] if log.exists() else []
    if not done or not done[-1]["best_step"]:
        raise SystemExit(f"{log}: no finished run that improved; give --checkpoint")
    return RUNS / run / f"steer_{done[-1]['best_step']:04d}.pt"


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", help="a file in the run folder; default: the best one")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    from v6_0_1.evaluate import build_gguf
    checkpoint = RUNS / args.run / args.checkpoint if args.checkpoint else best_checkpoint(args.run)
    out = args.out or GGUF_DIR / f"{args.run}_{checkpoint.stem}.gguf"
    classes = build_gguf(checkpoint, out)
    print(f"{out}: {classes}, {out.stat().st_size / 1e9:.2f} GB")
    return out


if __name__ == "__main__":
    main()
