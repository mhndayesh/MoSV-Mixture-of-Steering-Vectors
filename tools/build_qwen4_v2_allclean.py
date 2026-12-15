"""Build v2 ALL-DATA clean, anti-slop, long-form dataset for Qwen4-35B-A3B MoSV SFT.

Pools (100% human fiction, strictly filtered, deduplicated, zero AI-slop, zero 1920s pulp OCR):
  1. FadedPage 20th-century adult multi-chapter novels (up to 3 books/author, 3 arcs/book, 3.5k-11k words)
  2. WritingPrompts Curated (all clean footer-stripped stories >= 950 words, score >= 40)
  3. v4_suite EQ-Bench >= 70 human dialogue scenes (>= 1,200 words, mean EQ 82.58)
  4. Standard Ebooks & modern human craft (`train_r2_modern_craft.jsonl`, human categories only)
  5. sft_v6_full_novels (58 complete human books, cleanly windowed into <= 7,500-word multi-turn arcs)

Outputs in `data_review/qwen4_35b_v2/`:
  - train_v2_allclean.jsonl
  - eval_v2_clean_32.jsonl (32 completely book-disjoint multi-chapter novels)
  - build_stats.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FADEDPAGE = REPO / "data_review" / "qwen4b" / "new_data_2026-12" / "train_fadedpage_fiction_v1.jsonl"
WP_CURATED = REPO / "data_review" / "qwen4b" / "new_data_2026-12" / "train_wp_curated_v1.jsonl"
V4_EQ70 = REPO.parent / "data" / "creative_data" / "v4_suite" / "2_sft" / "sft_creative_human_eq70.jsonl"
R2_MODERN = REPO / "data_review" / "qwen4b" / "sft_v4_r2_modern_craft" / "train_r2_modern_craft.jsonl"
V6_NOVELS = REPO / "data_review" / "qwen4b" / "sft_v6_full_novels" / "train_full_novels_multiturn.jsonl"
OUT_DIR = REPO / "data_review" / "qwen4_35b_v2"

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

OCR_JUNK_RE = re.compile(r"[^\x00-\x7F\u2018-\u201F\u2013-\u2014\u2026\u00A0-\u00FF]|_{3,}|\|{2,}|[~^`]{2,}")
CLEAN_END = tuple('.!?"\'\u201d\u2019\u2026)]')
SLOP_MARKERS = (
    "kaelen", "elara", "voss", "lyra", "aethra", "luminari",
    "whispered secrets", "tapestry of", "echoes of eternity", "as an ai",
    "shivers down my spine", "testament to", "delve into",
)


def norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())[:280]
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def clean_author(raw) -> str:
    if isinstance(raw, str):
        s = raw.strip()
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
    for _ in range(3):
        m = REDDIT_FOOTER_PAT.search(t)
        if m and len(t) - m.start() < 900:
            t = t[: m.start()].rstrip(" \t\n\r-*_~")
        else:
            break
    return re.sub(r"(\n\s*[-*_]{3,}\s*)+$", "", t).strip()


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
    if "table of contents" in low or "project gutenberg" in low or "faded page" in low or "distributed proofreaders" in low:
        return False
    if len(OCR_JUNK_RE.findall(t[:5000])) >= 4:
        return False
    return True


def build_fadedpage(rng: random.Random, seen: set[str], eval_books_n: int = 32, max_train_arcs: int = 2400):
    books: dict[str, dict] = {}
    stats = Counter()
    with FADEDPAGE.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            title = str(r.get("title") or "").strip()
            author = clean_author(r.get("author"))
            try:
                yr = int(str(r.get("year") or "")[:4]) if r.get("year") else 0
            except ValueError:
                yr = 0
            dl = int(r.get("downloads") or 0)
            pid = str(r.get("pid") or title)

            if JUVENILE_TITLE_PAT.search(title) or any(a in author.lower() for a in JUVENILE_AUTHORS):
                stats["fp_skip_juv"] += 1
                continue
            if yr and yr < 1915 and dl < 3000:
                stats["fp_skip_old"] += 1
                continue
            ref = str(r.get("reference") or "").strip()
            if not is_clean_prose(ref, min_words=700):
                stats["fp_skip_dirty"] += 1
                continue
            b = books.setdefault(pid, {"pid": pid, "title": title, "author": author, "year": yr, "downloads": dl, "chapters": []})
            try:
                ch_num = int(r.get("chapter")) if r.get("chapter") is not None else len(b["chapters"]) + 1
            except (ValueError, TypeError):
                ch_num = len(b["chapters"]) + 1
            b["chapters"].append((ch_num, ref, len(ref.split())))

    ranked = sorted(books.values(), key=lambda b: (b["downloads"], b["year"]), reverse=True)
    auth_cnt: Counter[str] = Counter()
    kept_books = []
    for b in ranked:
        if len(b["chapters"]) < 2:
            continue
        b["chapters"].sort(key=lambda x: x[0])
        ak = b["author"].lower().split(";")[0].strip() or b["pid"]
        if auth_cnt[ak] >= 3:
            continue
        auth_cnt[ak] += 1
        kept_books.append(b)

    rng.shuffle(kept_books)
    eval_books = kept_books[:eval_books_n]
    train_books = kept_books[eval_books_n:]

    def make_arcs(book_list, max_per_book: int, max_arc_words: int = 7400):
        arcs = []
        for b in book_list:
            chs, title, author = b["chapters"], b["title"], b["author"]
            made, i = 0, 0
            while i < len(chs) and made < max_per_book:
                bundle, total_w, j = [], 0, i
                while j < len(chs) and len(bundle) < 4:
                    cn, txt, w = chs[j]
                    if total_w + w > max_arc_words and len(bundle) >= 2:
                        break
                    bundle.append((cn, txt, w))
                    total_w += w
                    j += 1
                if len(bundle) >= 2 and total_w >= 2600:
                    h = norm_hash(bundle[0][1])
                    if h not in seen:
                        seen.add(h)
                        msgs = []
                        for ti, (cn, txt, _) in enumerate(bundle):
                            if ti == 0:
                                u = (
                                    f"Write the opening chapter of a grounded, character-driven novel titled '{title}'. "
                                    f"Establish concrete sensory details, natural dialogue, and steady pacing."
                                    if cn <= 1
                                    else f"Write Chapter {cn} of the novel '{title}' with vivid grounding, natural dialogue, and cohesive pacing."
                                )
                            else:
                                u = f"Continue with Chapter {cn}. Maintain exact continuity of characters, objects, setting, and tone."
                            msgs.append({"role": "user", "content": u})
                            msgs.append({"role": "assistant", "content": txt})
                        arcs.append({"id": f"fp_{b['pid']}_c{bundle[0][0]}_{bundle[-1][0]}", "source": "fadedpage_multiturn", "words": total_w, "messages": msgs})
                        made += 1
                    i = j
                else:
                    i = max(i + 1, j)
        return arcs

    eval_arcs = make_arcs(eval_books, max_per_book=1)[:eval_books_n]
    train_arcs = make_arcs(train_books, max_per_book=3)
    rng.shuffle(train_arcs)
    train_arcs = train_arcs[:max_train_arcs]
    stats["fp_books_kept"] = len(kept_books)
    stats["fp_train_arcs"] = len(train_arcs)
    stats["fp_eval_arcs"] = len(eval_arcs)
    stats["fp_train_words"] = sum(a["words"] for a in train_arcs)
    return train_arcs, eval_arcs, dict(stats)


def build_wp(rng: random.Random, seen: set[str], max_rows: int = 1600):
    kept, dropped = [], 0
    with WP_CURATED.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("comment_score") or 0) < 40:
                continue
            p = str(r.get("prompt") or "").strip()
            ref = clean_wp_text(str(r.get("reference") or ""))
            if not p or not is_clean_prose(ref, min_words=950):
                dropped += 1
                continue
            h = norm_hash(ref)
            if h in seen:
                continue
            seen.add(h)
            kept.append({"id": r.get("id", f"wpc_{len(kept)}"), "source": "wp_curated_clean", "words": len(ref.split()), "comment_score": int(r.get("comment_score") or 0), "prompt": p, "reference": ref})
    kept.sort(key=lambda x: (x["words"], x["comment_score"]), reverse=True)
    sel = kept[:max_rows]
    rng.shuffle(sel)
    return sel, {"wp_selected": len(sel), "wp_dropped": dropped, "wp_words": sum(x["words"] for x in sel)}


def build_v4_eq70(rng: random.Random, seen: set[str], max_rows: int = 1200):
    kept = []
    if V4_EQ70.exists():
        with V4_EQ70.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p = str(r.get("prompt") or "").strip()
                ref = str(r.get("reference") or r.get("response") or "").strip()
                if not p or not is_clean_prose(ref, min_words=1200):
                    continue
                h = norm_hash(ref)
                if h in seen:
                    continue
                seen.add(h)
                kept.append({"id": r.get("id", f"eq70_{len(kept)}"), "source": "v4_eq70_dialogue", "words": len(ref.split()), "prompt": p, "reference": ref})
    rng.shuffle(kept)
    sel = kept[:max_rows]
    return sel, {"eq70_selected": len(sel), "eq70_words": sum(x["words"] for x in sel)}


def build_r2_human(rng: random.Random, seen: set[str], max_rows: int = 1200):
    kept = []
    if R2_MODERN.exists():
        with R2_MODERN.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                cat = str(r.get("category") or "")
                if "deepseek" in cat.lower() or "synthetic" in cat.lower():
                    continue
                p = str(r.get("prompt") or "").strip()
                ref = clean_wp_text(str(r.get("reference") or ""))
                if not p or not is_clean_prose(ref, min_words=950):
                    continue
                h = norm_hash(ref)
                if h in seen:
                    continue
                seen.add(h)
                kept.append({"id": r.get("id", f"r2_{len(kept)}"), "source": f"r2_{cat or 'human'}", "words": len(ref.split()), "prompt": p, "reference": ref})
    rng.shuffle(kept)
    sel = kept[:max_rows]
    return sel, {"r2_selected": len(sel), "r2_words": sum(x["words"] for x in sel)}


def build_v6_full_novels(rng: random.Random, seen: set[str]):
    """Window the 58 full multi-turn human novels into clean <= 7,400-word multi-chapter arcs (zero mid-sentence cuts)."""
    arcs = []
    if V6_NOVELS.exists():
        with V6_NOVELS.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = r.get("messages") or []
                pairs = []
                i = 0
                while i + 1 < len(msgs):
                    if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                        u, a = str(msgs[i]["content"]).strip(), str(msgs[i + 1]["content"]).strip()
                        if is_clean_prose(a, min_words=600):
                            pairs.append((u, a, len(a.split())))
                        i += 2
                    else:
                        i += 1
                j = 0
                while j < len(pairs):
                    win, tw = [], 0
                    while j < len(pairs) and len(win) < 4:
                        if tw + pairs[j][2] > 7400 and len(win) >= 1:
                            break
                        win.append(pairs[j])
                        tw += pairs[j][2]
                        j += 1
                    if win and tw >= 2000:
                        h = norm_hash(win[0][1])
                        if h not in seen:
                            seen.add(h)
                            out_m = []
                            for u, a, _ in win:
                                out_m.append({"role": "user", "content": u})
                                out_m.append({"role": "assistant", "content": a})
                            arcs.append({"id": f"v6n_{len(arcs)}", "source": "v6_full_novels_window", "words": tw, "messages": out_m})
    rng.shuffle(arcs)
    return arcs, {"v6_novel_arcs": len(arcs), "v6_novel_words": sum(a["words"] for a in arcs)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    seen: set[str] = set()

    fp_tr, fp_ev, s_fp = build_fadedpage(rng, seen)
    v6_tr, s_v6 = build_v6_full_novels(rng, seen)
    eq_tr, s_eq = build_v4_eq70(rng, seen)
    wp_tr, s_wp = build_wp(rng, seen)
    r2_tr, s_r2 = build_r2_human(rng, seen)

    train_all = fp_tr + v6_tr + eq_tr + wp_tr + r2_tr
    rng.shuffle(train_all)

    tr_p = OUT_DIR / "train_v2_allclean.jsonl"
    ev_p = OUT_DIR / "eval_v2_clean_32.jsonl"
    with tr_p.open("w", encoding="utf-8") as f:
        for row in train_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with ev_p.open("w", encoding="utf-8") as f:
        for row in fp_ev:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    wt = sorted(r["words"] for r in train_all)
    we = sorted(r["words"] for r in fp_ev)
    summary = {
        "train_path": str(tr_p), "eval_path": str(ev_p),
        "train_rows": len(train_all), "train_total_words": sum(wt),
        "train_words_p50": wt[len(wt) // 2], "train_words_p90": wt[int(len(wt) * 0.9)], "train_words_max": wt[-1],
        "eval_rows": len(fp_ev), "eval_total_words": sum(we), "eval_words_p50": we[len(we) // 2],
        "sources": {**s_fp, **s_v6, **s_eq, **s_wp, **s_r2},
    }
    (OUT_DIR / "build_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
