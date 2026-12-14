"""One result file for a trained model: the numbers of its run and of its test, and nothing else (no prompts, no answers).

    python -m mosv.summary --run NAME --report data/report --out results/my_model.json
    python -m mosv.summary --run NAME --report data/report --tuned-report data/report_tuned --out results/my_model.json
The run's log gives the router's accuracy, the experts' held-out loss and, when step 3 ran, the router tune. Each report
is the .json that mosv.compare wrote. The file names its sources, so every number can be traced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mosv.config import ROOT
from mosv.files import RUNS
from mosv.model import TARGET


def last(events: list[dict], kind: str) -> dict | None:
    found = [e for e in events if e["event"] == kind]
    return found[-1] if found else None


def place(path: Path) -> str:
    """The path as written from the repo root, with forward slashes: no machine name in a public file."""
    path = path.resolve()
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def gguf(path: Path) -> dict:
    """Which file was tested: its name, size and sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            digest.update(part)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def test(report: Path, model: Path | None = None) -> dict:
    """A compare report plus its totals over all topics (and the tested file, when given)."""
    topics = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    total = {k: sum(t.get(k, 0) for t in topics.values()) for k in ("prompts", "better", "worse", "same", "cut_off_base", "cut_off_mosv")}
    total |= {f"guard_passed_{m}": sum(round(t[f"guard_{m}"] * t["prompts"]) for t in topics.values() if f"guard_{m}" in t) for m in ("base", "mosv")}
    return {"source": place(report.with_suffix(".json")), **({"gguf": gguf(model)} if model else {}), "total": total, "topics": topics}


def summary(run: str, report: Path, tuned_report: Path | None, model: Path | None = None, tuned_model: Path | None = None,
            notes: list[str] | None = None) -> dict:
    log = RUNS / run / "log.jsonl"
    events = [json.loads(line) for line in log.open(encoding="utf-8")]
    start, router, levels, done, tune = (last(events, k) for k in ("start", "router", "levels", "done", "router_tune"))
    best = next(e for e in events if e["event"] == "eval" and e["step"] == done["best_step"])
    steps = [e for e in events if e["event"] == "step"]
    out = {
        "model": TARGET.name, "run": run, "source": place(log), "classes": start["classes"], "layers": start["layers"],
        "training_answers": start["kept"], "trained": start["train"], "held_out": start["held_out"],
        # the router as it was fitted (before any tune). With --reuse-router the counts are those of the run that fitted it
        "router": {k: router[k] for k in ("texts", "sampled_tokens", "held_out_accuracy") if k in router},
        "experts": {"steps": done["steps"], "best_step": done["best_step"], "held_out_loss_base": levels["base_ce"],
                    "held_out_loss_told_the_rules": levels["teacher_ce"], "held_out_loss": done["best_val_ce"],
                    "gap_closed": best["gap_closed"], "held_out_loss_base_by_topic": levels["base_by_topic"],
                    "held_out_loss_by_topic": best["val_by_topic"],
                    "seconds_per_step_median": sorted(e["seconds"] for e in steps)[len(steps) // 2],
                    "peak_gb": max(e["peak_gb"] for e in steps)},
        "test": test(report, model),
    }
    if tune:
        out["router_tune"] = {k: tune[k] for k in ("checkpoint", "texts", "kept", "before", "after", "seconds")}
    if tuned_report:
        out["test_after_router_tune"] = test(tuned_report, tuned_model)
    if notes:
        out["notes"] = notes
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--report", type=Path, required=True, help="the --out given to mosv.compare for the run's best checkpoint")
    p.add_argument("--tuned-report", type=Path, help="the --out given to mosv.compare for steer_tuned.pt (after --tune-router)")
    p.add_argument("--model", type=Path, help="the GGUF that --report tested: its name, size and sha256 are recorded")
    p.add_argument("--tuned-model", type=Path, help="the GGUF that --tuned-report tested")
    p.add_argument("--note", action="append", help="a sentence a reader of the file must know (may be given more than once)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    result = summary(args.run, args.report, args.tuned_report, args.model, args.tuned_model, args.note)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    total = result["test"]["total"]
    print(f"{args.out}: {total['prompts']} prompts, better {total['better']} worse {total['worse']} same {total['same']}")


if __name__ == "__main__":
    main()
