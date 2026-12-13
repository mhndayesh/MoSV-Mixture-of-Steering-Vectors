"""Round-3 length-aware SFT dataset builder (CPU-only, no GPU needed).

SFT-v1/v2/v3 trained on prompt->reference pairs where the prompt NEVER stated a target length, so the model
learned voice but not length conditioning: mid-section drafts came out at 0.18x the reference span and full
chapters ran to the length cap (see results/samples/sft_v3_vs_v2_vs_base_comparison.json).

This builder rewrites every v7 training prompt with an explicit word budget derived from its own reference
span, optionally upsamples the weak granularities (MID_SECTION_ONLY / TWO_SECTIONS_PARTIAL / FULL_CHAPTER),
and emits JSONL ready for `python -m mosv.sft_experts --data ...` (rows keep `prompt` + `reference`).

Usage:
    python -m mosv.build_sft_v8_length_aware                      # full build -> data_review/qwen4b/v8_length_aware/
    python -m mosv.build_sft_v8_length_aware --limit 50 --out-dir /tmp/v8_smoke   # smoke test
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = (
    ROOT / "data_review" / "qwen4b" / "v7_novels_round2" / "prompts_v7_stage1.jsonl",
    ROOT / "data_review" / "qwen4b" / "v7_novels_round2" / "prompts_v7_stage2.jsonl",
)
DEFAULT_OUT_DIR = ROOT / "data_review" / "qwen4b" / "v8_length_aware"

# Granularities where SFT-v3 undershot, overshot, or looped into filler (the weak spots).
WEAK_GRANULARITIES = ("MID_SECTION_ONLY", "TWO_SECTIONS_PARTIAL", "FULL_CHAPTER")

BUDGET_MARKER = "Target length:"

# Spans smaller than this get no budget line: "approximately 14 words" is degenerate conditioning, and the
# handful of tiny FINALE/MID references (<100 words, ~0.5% of rows) stay prompt-only.
MIN_BUDGET_WORDS = 100


def budget_line(ref_words: int, tolerance: float = 0.20) -> str:
    lo = max(50, int(round(ref_words * (1 - tolerance))))
    hi = int(round(ref_words * (1 + tolerance)))
    return (
        f"\n\n{BUDGET_MARKER} approximately {ref_words} words ({lo}-{hi} acceptable). "
        f"End the section naturally at that length: do not stop early, and do not pad with filler or repeated beats."
    )


def inject_budget(row: dict, tolerance: float = 0.20) -> dict:
    """Append the explicit word-budget line to a training prompt (idempotent; skips tiny references)."""
    row = dict(row)
    ref_words = int(row.get("reference_words") or len((row.get("reference") or "").split()))
    if BUDGET_MARKER not in row.get("prompt", "") and ref_words >= MIN_BUDGET_WORDS:
        row["prompt"] = row["prompt"].rstrip() + budget_line(ref_words, tolerance)
        row["length_budget_words"] = ref_words
    return row


def read_rows(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("reference") and r.get("prompt"):
                rows.append(r)
            if limit and len(rows) >= limit:
                break
    return rows


def build_rows(inputs: list[Path], repeat_weak: int, tolerance: float, limit_per_input: int = 0) -> tuple[list[dict], dict]:
    """Merge inputs, inject budgets, dedupe by id, optionally upsample weak granularities."""
    seen: set[str] = set()
    out: list[dict] = []
    per_split: dict[str, list[dict]] = {}
    for path in inputs:
        split_rows = []
        for r in read_rows(path, limit_per_input):
            rid = str(r.get("id") or "")
            if rid and rid in seen:
                continue
            seen.add(rid)
            row = inject_budget(r, tolerance)
            out.append(row)
            split_rows.append(row)
        per_split[path.stem.replace("prompts_", "").replace(".jsonl", "")] = split_rows

    weak_counts_before = Counter(r.get("granularity") for r in out)
    if repeat_weak > 1:
        extra = [dict(r) for r in out if r.get("granularity") in WEAK_GRANULARITIES for _ in range(repeat_weak - 1)]
        # keep ids unique-ish for traceability but mark repeats
        for i, r in enumerate(extra):
            r["repeat_of"] = r.get("id")
            r["id"] = f"{r.get('id')}#rep{i}"
        out.extend(extra)

    stats = {
        "rows_total": len(out),
        "granularity_counts": dict(sorted(Counter(r.get("granularity") for r in out).items())),
        "weak_granularities": list(WEAK_GRANULARITIES),
        "repeat_weak": repeat_weak,
        "budget_words_min_median_max": None,  # filled by caller if desired
    }
    budgets = [int(r["length_budget_words"]) for r in out if r.get("length_budget_words")]
    if budgets:
        stats["budget_words_min_median_max"] = [min(budgets), int(statistics.median(budgets)), max(budgets)]
    stats["rows_without_budget_line"] = len(out) - len(budgets)
    return out, stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", type=Path, default=list(DEFAULT_INPUTS))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--repeat-weak", type=int, default=2,
                    help="upsample factor for MID_SECTION_ONLY/TWO_SECTIONS_PARTIAL/FULL_CHAPTER rows (1 = off)")
    ap.add_argument("--tolerance", type=float, default=0.20, help="+/- fraction of the reference word budget")
    ap.add_argument("--limit-per-input", type=int, default=0, help="smoke test: take first N rows per input file")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, stats = build_rows(args.inputs, args.repeat_weak, args.tolerance, args.limit_per_input)

    # Write one output file per input split (stage1/stage2 stay separate so the trainer can weight them),
    # plus a merged file for convenience. sft_experts only reads `prompt` + `reference`.
    written = {}
    for path in args.inputs:
        # prompts_v7_stage1 -> stage1  (strip any version prefix so output reads prompts_v8_stage1)
        split_name = re.sub(r"^prompts_(v\d+_)?", "", path.stem) or path.stem
        rows = []
        seen_ids = set()
        for r in read_rows(path, args.limit_per_input):
            rid = str(r.get("id") or "")
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            row = inject_budget(r, args.tolerance)
            rows.append(row)
            if args.repeat_weak > 1 and row.get("granularity") in WEAK_GRANULARITIES:
                for k in range(args.repeat_weak - 1):
                    rep = dict(row)
                    rep["id"] = f"{rid}#rep{k}"
                    rep["repeat_of"] = rid
                    rows.append(rep)
        out_path = args.out_dir / f"prompts_v8_{split_name}.jsonl"
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(out_path)
        written[out_path.name] = len(rows)

    merged = args.out_dir / "prompts_v8_all.jsonl"
    tmp = merged.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows), encoding="utf-8")
    tmp.replace(merged)
    written[merged.name] = len(all_rows)

    stats["written_files"] = written
    (args.out_dir / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    print(f"[v8] wrote {sum(v for k, v in written.items() if k != merged.name)} split rows + merged -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()