"""v6: attach the real author's continuation (`reference`) to every v5 prompt, unchanged otherwise.

The v5 prompt bank was cut from real novels, so for every prompt we know exactly what the author wrote next.
v6 grades each draft against that text instead of on an absolute 1-5 scale. CPU only; reuses the curation cache.

    python -m mosv.references_v6            # writes data_review/qwen4b/v6_novels/*.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mosv.curate_novels_v5 import extract_candidates

SRC = Path("data_review/qwen4b/v5_novels")
DST = Path("data_review/qwen4b/v6_novels")
FILES = ("prompts_v5_stage1.jsonl", "prompts_v5_stage2.jsonl", "eval_v5_24_long_horizon.jsonl")


def sections(cand: dict, meta: dict) -> dict[str, str]:
    paras = cand["paras"]
    p_mid, p_end = meta["mid_start_p"], meta["end_start_p"]
    return {
        "open": "\n\n".join(paras[:p_mid]).strip(),
        "mid": "\n\n".join(paras[p_mid:p_end]).strip(),
        "end": "\n\n".join(paras[p_end:]).strip(),
        "full": "\n\n".join(paras).strip(),
    }


def reference_for(row_id: str, cands: dict, curated: dict, by_book: dict) -> str | None:
    """Map a v5 prompt id back to the exact real text it asks the model to write."""
    for suffix, keys in (("_partial_open_mid", ("open", "mid")), ("_partial_mid_end", ("mid", "end")),
                         ("_standalone", ("full",)), ("_open", ("open",)), ("_mid", ("mid",)),
                         ("_end", ("end",)), ("_full", ("full",))):
        if row_id.endswith(suffix):
            uid = row_id[: -len(suffix)]
            if uid not in cands or uid not in curated:
                return None
            sec = sections(cands[uid], curated[uid])
            return "\n\n".join(sec[k] for k in keys)
    for tag, s_a, s_b in (("_2CH_1_2", "CH1", "CH2"), ("_2CH_2_3", "CH2", "CH3"), ("_2CH_ENDGAME", "END_PENULTIMATE", "END_FINALE")):
        if row_id.endswith(tag):
            st = by_book.get(row_id[: -len(tag)], {})
            if s_a not in st or s_b not in st:
                return None
            ua, ub = st[s_a], st[s_b]
            fa = sections(cands[ua], curated[ua])["full"]
            fb = sections(cands[ub], curated[ub])["full"]
            return f"{fa}\n\n## Chapter {cands[ub]['ch_num']}\n\n{fb}"
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dst", type=Path, default=DST)
    args = ap.parse_args(argv)

    cands = {c["uid"]: c for c in extract_candidates()[0]}
    curated = {}
    for line in (args.src / "curated_chapters.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                curated[r["uid"]] = r
    by_book: dict[str, dict[str, str]] = {}
    for uid, m in curated.items():
        by_book.setdefault(m["book_id"], {})[m["stage"]] = uid

    args.dst.mkdir(parents=True, exist_ok=True)
    for fname in FILES:
        rows = [json.loads(l) for l in (args.src / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        kept, missing = [], 0
        for r in rows:
            ref = reference_for(r["id"], cands, curated, by_book)
            if not ref:
                missing += 1
                continue
            r["reference"] = ref
            r["reference_words"] = len(ref.split())
            kept.append(r)
        out = args.dst / fname.replace("v5", "v6")
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
        words = sorted(r["reference_words"] for r in kept) or [0]
        print(f"{out.name}: {len(kept)}/{len(rows)} with reference (missing {missing}) | "
              f"ref words median={words[len(words) // 2]} p90={words[int(0.9 * (len(words) - 1))]}", flush=True)


if __name__ == "__main__":
    main()
