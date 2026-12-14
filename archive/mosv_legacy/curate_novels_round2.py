"""Round-2 Overnight Real-Novel & Human Short-Story Curator (`Qwen4-35B-A3B` 4-Slot Zero-Spill ROCm).

Expands Round 1 (`v6_novels`, 202 books) across the remaining unused fiction novels and short-story collections in
`Nelathan/standardebooks` (plus human short stories in `sft_creative_human_eq70.jsonl`), strictly book-disjoint from
all Round-1 training and evaluation sets:
  1. Filters out all plays, poetry, philosophy, memoirs, and non-fiction treatises; requires real narrative dialogue
     density and natural prose paragraph structure, prioritizing brisk page-turner & 20th-century authors first.
  2. Extracts up to 8 structural chapters per novel (`CH1`, `CH2`, `CH3`, `MID_EARLY`, `MID`, `MID_LATE`,
     `END_PENULTIMATE`, `END_FINALE`) + standalone short stories.
  3. Runs 4-slot zero-spill `Qwen4-35B-A3B` (`local_judge_server(slots=4, mode="rocm")`) to score the 25-Pt Basic
     Reader Rubric, locate organic `[P0..PN]` Opening/Mid/End transitions, classify chapter bridges, and extract
     non-spoiling premise + beat goals — streaming every chapter immediately to `curated_chapters.jsonl`.
  4. Every `--rebuild-every` chapters (and at completion), rebuilds `prompts_v7_stage1.jsonl`, `prompts_v7_stage2.jsonl`,
     and `eval_v7_24_long_horizon.jsonl` WITH `reference` and `reference_words` already attached so the dataset is
     100% ready for Round-2 SFT even if stopped early in the morning.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

os.environ.setdefault("MOSV_MODEL", "qwen4b")

from mosv.curate_novels_v5 import (
    COLLECTION_HINTS,
    SKIP_HEADS,
    build_prompt_bank,
    clean_markdown_prose,
    curate_one_chapter,
    passes_quality_gate,
    write_curation_report,
)
from mosv.references_v6 import reference_for
from mosv.reward_writing import local_judge_server, sample_wddm_vram

EXCLUDED_AUTHORS = {
    "william shakespeare", "george bernard shaw", "aristotle", "plato", "immanuel kant",
    "friedrich nietzsche", "henry david thoreau", "ralph waldo emerson", "charles darwin",
    "karl marx", "adam smith", "john stuart mill", "thomas hobbes", "john locke", "david hume",
    "baruch spinoza", "rené descartes", "rene descartes", "francis bacon", "michel de montaigne",
    "blaise pascal", "marcus aurelius", "epictetus", "seneca", "plutarch", "tacitus", "thucydides",
    "herodotus", "cicero", "julius caesar", "sun tzu", "laozi", "confucius", "st. augustine",
    "thomas aquinas", "martin luther", "john bunyan", "john milton", "dante alighieri", "homer",
    "virgil", "ovid", "sophocles", "euripides", "aeschylus", "aristophanes", "henrik ibsen",
    "august strindberg", "molière", "moliere", "jean racine", "pierre corneille",
    "christopher marlowe", "ben jonson", "john webster", "richard brinsley sheridan",
    "oliver goldsmith_plays", "oscar wilde_plays", "alfred, lord tennyson", "william wordsworth",
    "samuel taylor coleridge", "john keats", "percy bysshe shelley", "lord byron", "robert browning",
    "elizabeth barrett browning", "walt whitman", "emily dickinson", "william blake", "robert burns",
    "w. b. yeats", "t. s. eliot", "ezra pound", "robert frost", "sigmund freud", "william james",
    "bertrand russell", "g. e. moore", "edward gibbon", "thomas babington macaulay", "thomas carlyle",
    "john ruskin", "matthew arnold", "samuel johnson", "james boswell", "benjamin franklin",
    "ulysses s. grant", "booker t. washington", "frederick douglass", "w. e. b. du bois",
    "apsley cherry-garrard", "richard francis burton", "joshua slocum", "charles lamb",
    "thomas de quincey", "william hazlitt", "walter pater", "cardinal newman", "john henry newman",
    "niccolò machiavelli", "niccolo machiavelli", "jean-jacques rousseau", "voltaire_essays",
    "alexis de tocqueville", "thorstein veblen", "max weber", "henri bergson", "arthur schopenhauer",
    "søren kierkegaard", "soren kierkegaard", "baruch de spinoza", "lucretius", "boethius",
    "edward whymper", "t. e. lawrence", "richard henry dana jr.", "helen keller", "john reed",
}

NON_FICTION_TITLE_RE = re.compile(
    r"\b(poems|poetry|sonnets|ballads|verse|odes|idylls|plays|tragedies|comedies|dramas|"
    r"essays|lectures|treatise|principles of|origin of species|inquiry into|critique of|"
    r"ethics|politics|republic|meditations|confessions|autobiography|memoirs of my life|"
    r"history of|letters of|speeches|sermons|apologia|philosoph|psychology|sociology|"
    r"tao te ching|analects|upanishads|bhagavad|koran|bible)\b",
    re.I,
)

PLAY_TEXT_RE = re.compile(r"(\bACT\s+[IVX1-5]+\b|\bSCENE\s+[IVX1-9]+\b|\bDRAMATIS\s+PERSONAE\b)", re.I)
DIALOGUE_QUOTE_RE = re.compile(r'(?:“[^”\n]{5,320}”|"[^"\n]{5,320}")')

PRIORITY_AUTHORS = (
    "jules verne", "edgar wallace", "bram stoker", "g. k. chesterton", "w. somerset maugham",
    "sinclair lewis", "willa cather", "joseph conrad", "mark twain", "j. sheridan le fanu",
    "h. rider haggard", "ford madox ford", "e. m. forster", "freeman wills crofts", "j. s. fletcher",
    "émile gaboriau", "emile gaboriau", "booth tarkington", "aldous huxley", "ambrose bierce",
    "saki", "h. h. munro", "katherine mansfield", "franz kafka", "karel čapek", "karel capek",
    "murray leinster", "jack vance", "clifford d. simak", "james h. schmitz", "lester del rey",
    "e. e. smith", "stanley g. weinbaum", "c. m. kornbluth", "h. beam piper", "mary roberts rinehart",
    "e. w. hornung", "sax rohmer", "anna katharine green", "r. austin freeman", "jacques futrelle",
    "arthur morrison", "robert w. chambers", "edgar allan poe", "henry james", "hermann hesse",
    "james joyce", "d. h. lawrence", "virginia woolf", "jane austen", "charles dickens",
    "fyodor dostoevsky", "leo tolstoy", "ivan turgenev", "nikolai gogol", "mikhail bulgakov",
    "honoré de balzac", "honore de balzac", "stendhal", "gustave flaubert", "émile zola", "emile zola",
    "victor hugo", "gaston leroux", "maurice leblanc", "rafael sabatini", "john buchan",
    "anthony hope", "stanley j. weyman", "baroness orczy", "franklin w. dixon", "l. m. montgomery",
    "george macdonald", "james branch cabell", "william morris", "l. frank bau", "kenneth grahame",
)


def load_round1_used_books(repo_root: Path) -> set[str]:
    used = set()
    for sub in ("v5_novels", "v6_novels"):
        d = repo_root / "data_review" / "qwen4b" / sub
        if not d.exists():
            continue
        for p in d.glob("*.jsonl"):
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for k in ("source_book", "title", "book_id"):
                        if r.get(k):
                            used.add(str(r[k]).strip().lower())
    return used


def extract_round2_candidates(repo_root: Path, max_chapter_words: int = 6200) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    used_r1 = load_round1_used_books(repo_root)
    cache_root = os.path.expanduser(r"~\.cache\huggingface\hub\datasets--Nelathan--standardebooks")
    parquets = sorted(glob.glob(os.path.join(cache_root, "**", "*.parquet"), recursive=True))
    if not parquets:
        raise SystemExit(f"Nelathan/standardebooks parquet cache not found under {cache_root}")

    rows = []
    for pf in parquets:
        rows.extend(pq.read_table(pf).to_pylist())

    # Group by author (priority authors first) and round-robin across authors so early batches span 80+ distinct voices!
    def _author_rank(alow: str) -> tuple[int, int, str]:
        for idx, pa in enumerate(PRIORITY_AUTHORS):
            if pa in alow:
                return (0, idx, alow)
        return (1, 0, alow)

    by_author: dict[str, list[dict]] = {}
    for r in rows:
        a_key = str(r.get("author") or "").strip().lower()
        by_author.setdefault(a_key, []).append(r)

    ordered_authors = sorted(by_author.keys(), key=_author_rank)
    interleaved_rows = []
    round_idx = 0
    while True:
        added = False
        for ak in ordered_authors:
            bucket = by_author[ak]
            if round_idx < len(bucket):
                interleaved_rows.append(bucket[round_idx])
                added = True
        if not added:
            break
        round_idx += 1
    rows = interleaved_rows

    candidates: list[dict] = []
    novels_used = 0
    collections_used = 0
    skipped_r1 = 0
    skipped_nonfic = 0

    for r in rows:
        author = str(r.get("author") or "").strip()
        title = str(r.get("title") or "").strip()
        text = str(r.get("text") or "")
        if not author or not title or not text:
            continue
        alow, tlow = author.lower(), title.lower()
        book_slug = hashlib.sha1(f"{author}::{title}".encode("utf-8")).hexdigest()[:10]
        sb_a = f"{author} - {title}".lower()
        sb_b = f"{author} — {title}".lower()
        if book_slug.lower() in used_r1 or tlow in used_r1 or sb_a in used_r1 or sb_b in used_r1:
            skipped_r1 += 1
            continue
        if alow in EXCLUDED_AUTHORS or NON_FICTION_TITLE_RE.search(title) or PLAY_TEXT_RE.search(text[:30000]):
            skipped_nonfic += 1
            continue

        total_words = len(text.split())
        n_quotes = len(DIALOGUE_QUOTE_RE.findall(text))
        if total_words < 14000 or n_quotes < 45:
            skipped_nonfic += 1
            continue

        parts = re.split(r"\n(?=#{1,3}\s+)", "\n" + text)
        chs = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            lines = part.splitlines()
            raw_head = lines[0].strip()
            head_clean = re.sub(r"^#{1,3}\s+", "", raw_head).strip().lower()
            if any(head_clean == sk or head_clean.startswith(sk + " ") for sk in SKIP_HEADS):
                continue
            body = "\n".join(lines[1:]).strip()
            wc = len(body.split())
            if wc < 550 or wc > max_chapter_words:
                continue
            paras = clean_markdown_prose(body)
            if len(paras) < 9:
                continue
            mean_pw = wc / max(len(paras), 1)
            if mean_pw < 12 or mean_pw > 165:
                continue
            chs.append({"heading": re.sub(r"^#{1,3}\s+", "", raw_head).strip(), "paras": paras, "words": wc})

        if not chs:
            continue

        is_collection = any(k in tlow for k in COLLECTION_HINTS) or len(chs) < 6
        if is_collection:
            collections_used += 1
            for s_idx, ch in enumerate(chs[:6]):
                if 900 <= ch["words"] <= 5600:
                    candidates.append({
                        "uid": f"{book_slug}_story_{s_idx}",
                        "book_id": book_slug,
                        "author": author,
                        "title": title,
                        "stage": "STANDALONE",
                        "ch_num": s_idx + 1,
                        "total_chs": len(chs),
                        "heading": ch["heading"],
                        "paras": ch["paras"],
                        "words": ch["words"],
                        "prev_ch_text": "",
                        "prev2_ch_text": "",
                    })
        else:
            novels_used += 1
            n = len(chs)
            picks = [
                ("CH1", 0),
                ("CH2", 1),
                ("CH3", 2),
                ("MID", n // 2),
                ("END_PENULTIMATE", n - 2),
                ("END_FINALE", n - 1),
            ]
            seen_idx = set()
            for stage, idx in picks:
                if idx in seen_idx or idx < 0 or idx >= n:
                    continue
                seen_idx.add(idx)
                ch = chs[idx]
                prev_txt = "\n\n".join(chs[idx - 1]["paras"]) if idx >= 1 else ""
                prev2_txt = "\n\n".join(chs[idx - 2]["paras"]) if idx >= 2 else ""
                candidates.append({
                    "uid": f"{book_slug}_{stage}_c{idx+1}",
                    "book_id": book_slug,
                    "author": author,
                    "title": title,
                    "stage": stage,
                    "ch_num": idx + 1,
                    "total_chs": n,
                    "heading": ch["heading"],
                    "paras": ch["paras"],
                    "words": ch["words"],
                    "prev_ch_text": prev_txt,
                    "prev2_ch_text": prev2_txt,
                })

    stats = {
        "total_books_cached": len(rows),
        "skipped_round1": skipped_r1,
        "skipped_nonfiction_or_drama": skipped_nonfic,
        "novels_used": novels_used,
        "collections_used": collections_used,
        "total_candidates": len(candidates),
    }
    return candidates, stats


def export_prompts_with_references(
    out_dir: Path,
    candidates_by_uid: dict[str, dict],
    curated_by_uid: dict[str, dict],
    tok,
    max_prefix_tokens: int,
    seed: int,
    corpus_stats: dict,
) -> tuple[int, int, int]:
    s1, s2, ev = build_prompt_bank(candidates_by_uid, curated_by_uid, tok, max_prefix_tokens=max_prefix_tokens, seed=seed)
    by_book: dict[str, dict[str, str]] = {}
    for uid, m in curated_by_uid.items():
        if not m.get("error"):
            by_book.setdefault(m["book_id"], {})[m["stage"]] = uid

    counts = []
    for fname, rows in (
        ("prompts_v7_stage1.jsonl", s1),
        ("prompts_v7_stage2.jsonl", s2),
        ("eval_v7_24_long_horizon.jsonl", ev),
    ):
        kept = []
        for r in rows:
            ref = reference_for(r["id"], candidates_by_uid, curated_by_uid, by_book)
            if not ref:
                continue
            r["reference"] = ref
            r["reference_words"] = len(ref.split())
            kept.append(r)
        tmp = out_dir / (fname + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        tmp.replace(out_dir / fname)
        counts.append(len(kept))

    all_curated = [curated_by_uid[uid] for uid in candidates_by_uid if uid in curated_by_uid]
    write_curation_report(out_dir, corpus_stats, all_curated, s1, s2, ev)
    return counts[0], counts[1], counts[2]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Round-2 overnight Qwen4-35B-A3B real-novel curator with reference attachment")
    ap.add_argument("--out-dir", type=Path, default=Path("data_review/qwen4b/v7_novels_round2"))
    ap.add_argument("--limit", type=int, default=2600, help="Target chapters to curate overnight (~6-8h on 4-slot Qwen4-35B-A3B; 0=all)")
    ap.add_argument("--max-prefix-tokens", type=int, default=11200)
    ap.add_argument("--rebuild-every", type=int, default=120, help="Rebuild ready-to-train v7 JSONLs every N curated chapters")
    ap.add_argument("--seed", type=int, default=102)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    from mosv.model import TARGET

    repo_root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "curated_chapters.jsonl"

    candidates, corpus_stats = extract_round2_candidates(repo_root)
    if args.limit > 0 and len(candidates) > args.limit:
        # Keep whole books together in priority order (priority authors first, then remaining novels)
        trimmed = []
        by_b: dict[str, list[dict]] = {}
        book_order = []
        for c in candidates:
            if c["book_id"] not in by_b:
                book_order.append(c["book_id"])
            by_b.setdefault(c["book_id"], []).append(c)
        for b in book_order:
            trimmed.extend(by_b[b])
            if len(trimmed) >= args.limit:
                break
        candidates = trimmed[: args.limit]

    candidates_by_uid = {c["uid"]: c for c in candidates}
    curated_by_uid: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    curated_by_uid[row["uid"]] = row

    todo = [c for c in candidates if c["uid"] not in curated_by_uid]
    print(f"[round2] corpus={corpus_stats} | selected_target={len(candidates)} | cached={len(curated_by_uid)} | todo={len(todo)}", flush=True)
    tok = AutoTokenizer.from_pretrained(TARGET.hf)

    if todo:
        t0 = time.time()
        with local_judge_server(slots=4, mode="rocm") as judge_url:
            with cache_path.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=4) as pool:
                futs = {pool.submit(curate_one_chapter, c, judge_url): c["uid"] for c in todo}
                done_n = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    cf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    cf.flush()
                    if not res.get("error"):
                        curated_by_uid[res["uid"]] = res
                    done_n += 1
                    if done_n % 12 == 0 or done_n == len(todo):
                        elapsed = time.time() - t0
                        kept_so_far = sum(1 for m in curated_by_uid.values() if passes_quality_gate(m))
                        print(
                            f"  [round2 {done_n}/{len(todo)}] {elapsed/60:.1f}m ({elapsed/done_n:.2f}s/ch) | "
                            f"gold_kept={kept_so_far} | vram={sample_wddm_vram()}",
                            flush=True,
                        )
                    if args.rebuild_every > 0 and (done_n % args.rebuild_every == 0):
                        n1, n2, nev = export_prompts_with_references(
                            args.out_dir, candidates_by_uid, curated_by_uid, tok, args.max_prefix_tokens, args.seed, corpus_stats
                        )
                        print(f"  [round2 checkpoint] exported ready-to-train stage1={n1}, stage2={n2}, eval={nev}", flush=True)

    n1, n2, nev = export_prompts_with_references(
        args.out_dir, candidates_by_uid, curated_by_uid, tok, args.max_prefix_tokens, args.seed, corpus_stats
    )
    print(f"[round2] DONE: stage1={n1}, stage2={n2} (total={n1+n2}), eval24={nev} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
