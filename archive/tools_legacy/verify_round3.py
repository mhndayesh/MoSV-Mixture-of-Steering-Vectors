"""One-command verification of the Round-3 length-aware training setup.

Runs from ANY working directory (all paths are absolute, derived from this file's location):
  functional checks  -> reward penalties fire correctly, v8 dataset integrity, eval length metrics
  unit tests         -> full pytest suite under tests/

Usage:
  "C:/Users/mhnda/.venvs/ai-training-rocm-windows/Scripts/python.exe" ^
      "C:/projects/ll steering  playground/MoSV-Mixture-of-Steering-Vectors/tools/verify_round3.py"

Exit code 0 = everything works. Non-zero = something failed (details printed).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def verify_rewards() -> None:
    print("=" * 62)
    print("1. REWARD PENALTIES (mosv/reward_writing.py)")
    print("=" * 62)
    from mosv.reward_writing import (length_fit_penalty, paragraph_repetition_penalty,
                                     programmatic_penalty)

    # length_fit_penalty(answer_words, ref_words) -> float in [0, 2]
    p_under = length_fit_penalty(553, 2992)   # 0.18x undershoot (real SFT-v3 failure)
    p_over = length_fit_penalty(4000, 1000)   # 4.0x overshoot
    p_ok = length_fit_penalty(1100, 1000)     # 1.1x inside dead zone [0.80, 1.30]
    check("undershoot 0.18x penalized hard", p_under >= 1.5, f"penalty={p_under}")
    check("overshoot 4.0x penalized", p_over > 0, f"penalty={p_over}")
    check("in-dead-zone 1.1x = zero penalty", p_ok == 0.0, f"penalty={p_ok}")
    check("missing ref_words is safe (no crash)", length_fit_penalty(500, None) == 0.0)

    # paragraph_repetition_penalty(text) -> (float in [0, 2.5], counts dict)
    loop_paras = [
        f"On January {14 + k}th he wrote a long letter to his brother about the farm and the coming harvest season."
        for k in range(8)
    ]
    p_loop, counts_loop = paragraph_repetition_penalty("\n\n".join(loop_paras))
    check("template bulletin loop flagged", p_loop >= 1.0, f"penalty={p_loop}, counts={counts_loop}")

    # Near-duplicate paragraphs: same skeleton, few words swapped (the real SFT-v3 bulletin mode).
    # Note: deep paraphrases with different vocabulary fall below char-level sim 0.62 by design;
    # those are covered by word-level n-gram penalties + the judge rubric.
    dup_paras = [
        "The protagonist arrived at the old mill just before sunset and noticed that the door was hanging open.",
        "The protagonist arrived at the old mill just before sunrise and noticed that the door was hanging open.",
        "The protagonist arrived at the old mill just before sunset and noticed that the gate was hanging open.",
        "The protagonist arrived at the old mill just after sunset and noticed that the door was hanging open.",
        "The protagonist arrived at the old mill just before sunset and noticed that the window was hanging open.",
        "The protagonist arrived at the new mill just before sunset and noticed that the door was hanging open.",
    ]
    p_dup, counts_dup = paragraph_repetition_penalty("\n\n".join(dup_paras))
    check("near-duplicate paragraphs flagged", p_dup > 0,
          f"penalty={p_dup}, dups={counts_dup.get('near_duplicate_paras')}")

    varied = ("The rain fell hard on the tin roof while Marcus counted the minutes until dawn finally broke.\n\n"
              "She arrived late and breathless, carrying a folder stamped with red ink that she refused to open.\n\n"
              "They argued about the map, about the money, about who had lied first about the missing shipment.\n\n"
              "Outside, a dog barked twice then fell silent, as if it too had decided the argument was pointless.\n\n"
              "The accountant slid a photograph across the table: a warehouse at night, lights blazing, no trucks.\n\n"
              "He laughed without humor and said the warehouse had burned down three years before any of this started.\n\n"
              "She finally opened the folder and inside was only a single sheet with one phone number written on it.")
    p_varied, _ = paragraph_repetition_penalty(varied)
    check("varied prose NOT flagged", p_varied == 0.0, f"penalty={p_varied}")

    # programmatic_penalty(prompt, answer, finish, zone_mode, ref_words) -> float in [0, 5]
    pp_bad = programmatic_penalty("Write a story.", "\n\n".join(loop_paras), ref_words=120)
    pp_good = programmatic_penalty("Write a story.", varied, ref_words=140)
    check("programmatic_penalty fires on loop + undershoot", pp_bad > 0, f"value={pp_bad}")
    check("programmatic_penalty near-zero on good draft", pp_good < 0.5, f"value={pp_good}")
    check("empty answer = max penalty 5.0", programmatic_penalty("p", "") == 5.0)


def verify_dataset() -> None:
    print()
    print("=" * 62)
    print("2. V8 DATASET INTEGRITY (streaming, memory-safe)")
    print("=" * 62)
    ds = ROOT / "data_review" / "qwen4b" / "v8_length_aware"
    stats_path = ds / "build_stats.json"
    check("build_stats.json present", stats_path.exists())
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        print(f"  build_stats: {json.dumps(stats, ensure_ascii=False)[:300]}")

    total_rows = budgeted = sampled = 0
    contract_ok = True
    for fn in ["prompts_v8_stage1.jsonl", "prompts_v8_stage2.jsonl"]:
        path = ds / fn
        if not path.exists():
            check(f"{fn} exists", False)
            continue
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:                      # streaming: no readlines() on 600 MB files
                n += 1
                if n % 97:                      # deterministic stride sample (~200/file)
                    continue
                sampled += 1
                row = json.loads(line)
                if "prompt" not in row or "reference" not in row:
                    contract_ok = False
                if "target length:" in (row.get("prompt") or "").lower():
                    budgeted += 1
        total_rows += n
        print(f"  {fn}: {n:,} rows")
    check("prompt+reference contract intact", contract_ok, f"{sampled}-row stride sample")
    check("budget line present in >=95% of sampled prompts",
          sampled > 0 and budgeted >= sampled * 0.95, f"{budgeted}/{sampled} sampled")
    check("dataset row count matches build (~19,697)", 19_000 <= total_rows <= 20_500,
          f"total={total_rows:,}")


def verify_eval_metrics() -> None:
    print()
    print("=" * 62)
    print("3. EVAL LENGTH METRICS (mosv/eval_novel_v5.py)")
    print("=" * 62)
    from mosv.eval_novel_v5 import length_fit_stats

    cmp_path = ROOT / "results" / "samples" / "sft_v3_vs_v2_vs_base_comparison.json"
    if cmp_path.exists():
        data = json.loads(cmp_path.read_text(encoding="utf-8"))
        stories = data.get("stories", data if isinstance(data, list) else [])
        rows = [{"ref_ratio": round(s["v3_words"] / s["ref_words"], 3)}
                for s in stories if s.get("ref_words")]
        lf = length_fit_stats(rows)
        check("length_fit_stats computes on real SFT-v3 data", lf.get("n_with_reference", 0) > 0,
              f"mean={lf.get('mean_ref_ratio')} dead-zone={lf.get('frac_in_dead_zone')} "
              f"n={lf.get('n_with_reference')}")
    else:
        check("comparison json found", False, str(cmp_path))
    check("length_fit_stats handles empty input safely", length_fit_stats([]).get("n_with_reference") == 0)


def verify_tests() -> bool:
    print()
    print("=" * 62)
    print("4. UNIT TESTS (pytest tests/)")
    print("=" * 62)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q", "--tb=short"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    tail = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.strip()][-3:]
    for ln in tail:
        print(f"  {ln}")
    ok = proc.returncode == 0
    check("pytest suite green", ok, f"exit={proc.returncode}")
    return ok


def main() -> int:
    print(f"Round-3 verification | repo: {ROOT}")
    print(f"python: {sys.executable}\n")
    verify_rewards()
    verify_dataset()
    verify_eval_metrics()
    tests_ok = verify_tests()

    print()
    print("=" * 62)
    n_pass, n_fail = len(PASS), len(FAIL)
    print(f"RESULT: {n_pass} passed, {n_fail} failed")
    if FAIL or not tests_ok:
        for name in FAIL:
            print(f"  FAILED: {name}")
        return 1
    print("ALL CHECKS GREEN -- training setup verified end-to-end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
