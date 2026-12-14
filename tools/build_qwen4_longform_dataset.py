"""Build clean, long-form multi-chapter SFT + eval datasets for Qwen4-35B-A3B MoSV training.

Sources audited 2026-12-14:
  1. FadedPage hand-proofread adult fiction (1920-1975 + high-download classics, juvenile series filtered,
     <= 2 books/author, raw author dict fixed, consecutive chapters stitched into 4k-14k word multi-turn novels).
  2. WritingPrompts curated (>= 1,100 words, comment_score >= 50, Reddit edit/sub footers stripped, clean endings).
  3. v4_suite EQ>=70 human dialogue scenes (>= 1,800 words, mean EQ 82.58).
  Excluded: 1920s pulp OCR files (77.4% truncated endings + magazine ads).

Outputs in `data_review/qwen4_35b/`:
  - train_longform_v1.jsonl  (mixed multi-turn full arcs + long single-turn stories)
  - eval_longform_v1.jsonl   (24 book-disjoint multi-turn & long-form validation examples)
  - build_stats.json
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FADEDPAGE = REPO / "data_review" / "qwen4b" / "new_data_2026-12" / "train_fadedpage_fiction_v1.jsonl"
WP_CURATED = REPO / "data_review" / "qwen4b" / "new_data_2026-12" / "train_wp_curated_v1.jsonl"
V4_EQ70 = REPO.parent / "creative data" / "v4_suite" / "2_sft" / "sft_creative_human_eq70.jsonl"
OUT_DIR = REPO / "data_review" / "qwen4_35b"

JUVENILE_TITLE_PAT = re.compile(
    r"\b(bobbsey twins|tom swift|abbey girls|pee-wee harris|rover boys|hardy boys|nancy drew|"
    r"malory towers|faraway tree|motor boys|outdoor girls|bunny brown|chalet school|st\.?\s*clare|"
    r"famous five|secret seven|find-outers|for youth|for boys|for girls|boy scouts|girl scouts|"
    r"camp fire girls|merryvale|x bar x boys|ted scott|don sturdy|honey bunch|six little bunkers|"
    r"little colonel|pollyanna|elsie dinsmore|patty fairfield|grace harlowe|betty gordon|ruth fielding|"
    r"baseball joe|dave porter|frank merriwell|billy whiskers|uncle wiggily|thornton burgess|"
    r"peter rabbit|winnie-the-pooh|bedtime stories|fairy tales for children)\b",
    re.I,
)

JUVENILE_AUTHORS = (
    "blyton", "stratemeyer", "hope, laura lee", "appleton, victor", "oxenham", "fitzhugh",
    "keene, carolyn", "dixon, franklin", "garman", "emerson, alice", "penrose, margaret",
    "breitenbach", "chapman, allen", "young, clarence", "garretson", "patchin", "wheeler, janet",
    "brent-dyer", "brazil, angela", "chaundler", "bruce, dorita",
)

REDDIT_FOOTER_PAT = re.compile(
    r"(?:\n+|\s{2,})(?:\*{0,2}(?:edit|note|author'?s? note|a/n|p\.?s\.?|shameless plug|thanks for reading|"
    r"if you (?:liked|enjoyed)|check out my|more (?:stories|of my writing)|subscribe to|part \d+|"
    r"r/[a-z0-9_]+|\/r\/[a-z0-9_]+|visit my sub|on my sub).*)$",
    re.I | re.S,
)

CLEAN_END = tuple('.!?"\'\u201d\u2019\u2026)]')
SLOP_MARKERS = ("kaelen", "elara", "voss", "whispered secrets", "tapestry of")


def clean_author(raw) -> str:
    if isinstance(raw, str):
        s = raw.strip()
        # Handle stringified Python list-of-dicts if flatten_authors wasn't applied to prompt
        if s.startswith("[{") and "realname" in s:
            names = re.findall(r"'realname':\s*'([^']+)'", s)
            if names:
                return "; ".join(dict.fromkeys(names))
        return s
    if isinstance(raw, list):
        names = []
        for x in raw:
            if isinstance(x, dict):
                nm = x.get("realname") or x.get("name") or ""
                if nm and (x.get("type") in (None, "", "author")):
                    names.append(nm)
            elif isinstance(x, str):
                names.append(x)
        return "; ".join(dict.fromkeys(names))
    return str(raw or "").strip()


def clean_wp_text(text: str) -> str:
    t = text.strip()
    # Iteratively strip trailing Reddit footers / edit notes
    for _ in range(3):
        m = REDDIT_FOOTER_PAT.search(t)
        if m and len(t) - m.start() < 900:
            t = t[: m.start()].rstrip(" \t\n\r-*_~")
        else:
            break
    # Strip trailing markdown horizontal rules
    t = re.sub(r"(\n\s*[-*_]{3,}\s*)+$", "", t).strip()
    return t


def is_clean_prose(text: str, min_words: int) -> bool:
    t = text.strip()
    if not t or not t.endswith(CLEAN_END):
        return False
    words = t.split()
    if len(words) < min_words:
        return False
    low = t.lower()
    if any(m in low for m in SLOP_MARKERS):
        return False
    # Reject tables of contents / index pages / excessive uppercase headers
    if low.count("table of contents") > 0 or low.count("project gutenberg") > 0 or low.count("faded page") > 0:
        return False
    return True


def build_fadedpage_longform(
    rng: random.Random,
    max_train_arcs: int = 1200,
    eval_books_target: int = 24,
    min_arc_words: int = 3500,
    max_arc_words: int = 13500,
) -> tuple[list[dict], list[dict], dict]:
    """Group FadedPage chapters by book (pid) into clean multi-turn multi-chapter stories."""
    books: dict[str, dict] = {}
    skipped_juv = 0
    skipped_old = 0
    skipped_dirty = 0

    with FADEDPAGE.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            title = str(r.get("title") or "").strip()
            author = clean_author(r.get("author"))
            year = r.get("year")
            try:
                yr = int(str(year)[:4]) if year else 0
            except ValueError:
                yr = 0
            dl = int(r.get("downloads") or 0)
            pid = str(r.get("pid") or title)

            if JUVENILE_TITLE_PAT.search(title) or any(a in author.lower() for a in JUVENILE_AUTHORS):
                skipped_juv += 1
                continue
            # Prefer modern 1920-1975 pacing, or high-download classics (>= 4000 downloads)
            if yr and yr < 1920 and dl < 4000:
                skipped_old += 1
                continue
            ref = str(r.get("reference") or "").strip()
            if not is_clean_prose(ref, min_words=700):
                skipped_dirty += 1
                continue

            b = books.setdefault(
                pid,
                {"pid": pid, "title": title, "author": author, "year": yr, "downloads": dl, "chapters": []},
            )
            ch_idx = r.get("chapter")
            try:
                ch_num = int(ch_idx) if ch_idx is not None else len(b["chapters"]) + 1
            except (ValueError, TypeError):
                ch_num = len(b["chapters"]) + 1
            b["chapters"].append((ch_num, ref, len(ref.split())))

    # Rank books by downloads (quality signal) + cap <= 2 books per author
    ranked = sorted(books.values(), key=lambda b: (b["downloads"], b["year"]), reverse=True)
    author_counts: Counter[str] = Counter()
    kept_books: list[dict] = []
    for b in ranked:
        if len(b["chapters"]) < 2:
            continue
        b["chapters"].sort(key=lambda x: x[0])
        auth_key = b["author"].lower().split(";")[0].strip() or b["pid"]
        if author_counts[auth_key] >= 2:
            continue
        author_counts[auth_key] += 1
        kept_books.append(b)

    # Split book-disjoint eval vs train (deterministic)
    rng.shuffle(kept_books)
    eval_books = kept_books[:eval_books_target]
    train_books = kept_books[eval_books_target:]

    def make_arcs(book_list: list[dict], max_arcs_per_book: int) -> list[dict]:
        arcs = []
        for b in book_list:
            chs = b["chapters"]
            title = b["title"]
            author = b["author"]
            book_arcs = 0
            i = 0
            while i < len(chs) and book_arcs < max_arcs_per_book:
                bundle = []
                total_w = 0
                j = i
                while j < len(chs) and len(bundle) < 5:
                    ch_num, txt, w = chs[j]
                    if total_w + w > max_arc_words and len(bundle) >= 2:
                        break
                    bundle.append((ch_num, txt, w))
                    total_w += w
                    j += 1
                if len(bundle) >= 2 and total_w >= min_arc_words:
                    messages = []
                    for turn_idx, (ch_num, txt, _w) in enumerate(bundle):
                        if turn_idx == 0:
                            if ch_num <= 1:
                                u = (
                                    f"Write the opening chapter of a richly detailed novel titled '{title}'. "
                                    f"Establish concrete setting, character voice, and grounded dramatic tension."
                                )
                            else:
                                u = (
                                    f"Write Chapter {ch_num} of the novel '{title}', maintaining vivid sensory detail, "
                                    f"sharp dialogue, and natural narrative pacing."
                                )
                        else:
                            u = (
                                f"Continue with the next chapter (Chapter {ch_num}). Keep all established characters, "
                                f"objects, timeline, and tone completely consistent while advancing the plot."
                            )
                        messages.append({"role": "user", "content": u})
                        messages.append({"role": "assistant", "content": txt})
                    arcs.append(
                        {
                            "id": f"fp_{b['pid']}_c{bundle[0][0]}_{bundle[-1][0]}",
                            "source": "fadedpage_longform_multiturn",
                            "title": title,
                            "author": author,
                            "year": b["year"],
                            "chapters": len(bundle),
                            "words": total_w,
                            "messages": messages,
                        }
                    )
                    book_arcs += 1
                    i = j
                else:
                    i = max(i + 1, j)
        return arcs

    eval_arcs = make_arcs(eval_books, max_arcs_per_book=1)[:eval_books_target]
    train_arcs = make_arcs(train_books, max_arcs_per_book=2)
    rng.shuffle(train_arcs)
    train_arcs = train_arcs[:max_train_arcs]

    stats = {
        "fadedpage_books_total_clean": len(books),
        "fadedpage_books_kept_after_author_cap": len(kept_books),
        "fadedpage_skipped_juvenile_chapters": skipped_juv,
        "fadedpage_skipped_pre1920_low_dl": skipped_old,
        "fadedpage_skipped_dirty": skipped_dirty,
        "fadedpage_train_arcs": len(train_arcs),
        "fadedpage_eval_arcs": len(eval_arcs),
        "fadedpage_train_words": sum(a["words"] for a in train_arcs),
        "fadedpage_eval_words": sum(a["words"] for a in eval_arcs),
    }
    return train_arcs, eval_arcs, stats


def build_wp_long(rng: random.Random, max_rows: int = 800, min_words: int = 1100, min_score: int = 50) -> tuple[list[dict], dict]:
    kept = []
    dropped = 0
    with WP_CURATED.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if int(r.get("comment_score") or 0) < min_score:
                continue
            prompt = str(r.get("prompt") or "").strip()
            ref = clean_wp_text(str(r.get("reference") or ""))
            if not prompt or not is_clean_prose(ref, min_words=min_words):
                dropped += 1
                continue
            w = len(ref.split())
            kept.append(
                {
                    "id": r.get("id", f"wpc_{len(kept)}"),
                    "source": "wp_curated_long_clean",
                    "words": w,
                    "comment_score": int(r.get("comment_score") or 0),
                    "prompt": prompt,
                    "reference": ref,
                }
            )
    # Sort by length * log(score) feel: prioritize longer + higher-voted modern stories
    kept.sort(key=lambda x: (x["words"], x["comment_score"]), reverse=True)
    selected = kept[:max_rows]
    rng.shuffle(selected)
    stats = {
        "wp_candidates_clean": len(kept),
        "wp_dropped_dirty_or_short": dropped,
        "wp_selected": len(selected),
        "wp_words": sum(x["words"] for x in selected),
    }
    return selected, stats


def build_v4_eq70_long(rng: random.Random, max_rows: int = 600, min_words: int = 1800) -> tuple[list[dict], dict]:
    kept = []
    if not V4_EQ70.exists():
        return [], {"v4_eq70_missing": True}
    with V4_EQ70.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            prompt = str(r.get("prompt") or "").strip()
            ref = str(r.get("reference") or r.get("response") or r.get("answer") or "").strip()
            if not prompt or not is_clean_prose(ref, min_words=min_words):
                continue
            w = len(ref.split())
            kept.append(
                {
                    "id": r.get("id", f"eq70_{len(kept)}"),
                    "source": "v4_eq70_dialogue_long",
                    "words": w,
                    "prompt": prompt,
                    "reference": ref,
                }
            )
    rng.shuffle(kept)
    selected = kept[:max_rows]
    stats = {
        "v4_eq70_candidates": len(kept),
        "v4_eq70_selected": len(selected),
        "v4_eq70_words": sum(x["words"] for x in selected),
    }
    return selected, stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    fp_train, fp_eval, fp_stats = build_fadedpage_longform(rng)
    wp_train, wp_stats = build_wp_long(rng)
    eq_train, eq_stats = build_v4_eq70_long(rng)

    train_all = fp_train + wp_train + eq_train
    rng.shuffle(train_all)

    train_path = OUT_DIR / "train_longform_v1.jsonl"
    eval_path = OUT_DIR / "eval_longform_v1.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in train_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for row in fp_eval:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    w_train = sorted(r["words"] for r in train_all)
    w_eval = sorted(r["words"] for r in fp_eval)
    summary = {
        "train_path": str(train_path),
        "eval_path": str(eval_path),
        "train_rows": len(train_all),
        "train_total_words": sum(w_train),
        "train_words_p50": w_train[len(w_train) // 2] if w_train else 0,
        "train_words_p90": w_train[int(len(w_train) * 0.9)] if w_train else 0,
        "train_words_max": w_train[-1] if w_train else 0,
        "eval_rows": len(fp_eval),
        "eval_total_words": sum(w_eval),
        "eval_words_p50": w_eval[len(w_eval) // 2] if w_eval else 0,
        "sources": {**fp_stats, **wp_stats, **eq_stats},
    }
    (OUT_DIR / "build_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
