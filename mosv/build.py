"""Build the GGUF: the base model plus a trained router and experts. CPU only.

    python -m mosv.build --run NAME                                   # the best checkpoint of the run
    python -m mosv.build --run NAME --checkpoint steer_0050.pt --out my_model.gguf
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mosv import model
from mosv.core import use_gguf_py
from mosv.files import GGUF_DIR, RUNS
from mosv.model import TARGET, need


def build_gguf(checkpoint: Path, out: Path) -> list[str]:
    """Write the shippable model: the base GGUF plus this checkpoint's router and experts. Returns its classes.

    Runs on the CPU. Base tensors are copied unchanged; the file uses llama.cpp's hy_v3 or gemma4 architecture.
    """
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")  # keep PyTorch off the cards: llama.cpp needs their memory
    use_gguf_py()
    need(checkpoint, TARGET.base_gguf)
    import torch

    saved = torch.load(checkpoint, weights_only=False)["steer"]
    layers = tuple(saved["layers"])
    if layers != TARGET.layers:
        raise SystemExit(f"{checkpoint} was trained at layers {layers}; the {TARGET.name} model uses {TARGET.layers}")
    width = saved["gate"][layers[0]].shape[1]  # the model's hidden size, read from the router matrix
    steer = model.make_steer(saved["classes"], width, "cpu", ff=saved["ff"])
    steer.load(saved)
    model.build_gguf(steer, out)
    return saved["classes"]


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
    checkpoint = RUNS / args.run / args.checkpoint if args.checkpoint else best_checkpoint(args.run)
    out = args.out or GGUF_DIR / f"{args.run}_{checkpoint.stem}.gguf"
    classes = build_gguf(checkpoint, out)
    print(f"{out}: {classes}, {out.stat().st_size / 1e9:.2f} GB")
    return out


if __name__ == "__main__":
    main()
