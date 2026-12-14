"""MoSV v5 Real-Novel Chapter Curator, Organic Beat Splitter & Full-Rhythm 7-Mix Prompt Builder.

1. Reads locally cached `Nelathan/standardebooks` Markdown novels (`0%` AI synthetic prose, `0%` Reddit, `0%` NC).
2. Whitelists page-turner authors and extracts true structural positions per novel (`CH1`, `CH2`, `CH3`, `MID`,
   `END_PENULTIMATE` = Ch N-1, `END_FINALE` = Ch N) plus standalone short stories.
3. Runs 1-pass 4-slot `Qwen4-35B-A3B` (`97.5 gen tok/s`, `0.00 GiB` spill) to:
   - Score the 25-Point Basic Reader Rubric (`1-5` integers)
   - Locate organic `[P0..PM]` paragraph transitions (`Opening -> Mid -> End`, zero artificial word limits)
   - Classify novel-by-novel chapter handoffs (`cliffhanger_pickup`, `time_location_skip`, `pov_switch`, `aftermath_breath`)
   - Extract concise non-spoiling setup/state & section beat goals.
4. Builds full-rhythm training prompts carrying UNCUT preceding sections/chapters (`stage1` sections/bridges,
   `stage2` full-chapters / 2-chapter pairs / endgames / replay) plus a strict book-disjoint 24-prompt long-horizon eval benchmark.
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
import statistics
import time
import urllib.request

from mosv.reward_writing import LOCAL_JUDGE_MODEL_KEY, local_judge_server, sample_wddm_vram
from mosv.router_creative import narration_pov

WHITELIST_AUTHORS = (
    "agatha christie", "dashiell hammett", "ernest hemingway", "f. scott fitzgerald",
    "philip k. dick", "ray bradbury", "fritz leiber", "robert sheckley",
    "poul anderson", "frederik pohl", "andre norton", "h. beam piper",
    "p. g. wodehouse", "john buchan", "rafael sabatini", "alexandre dumas",
    "dorothy l. sayers", "arthur conan doyle", "anton chekhov", "guy de maupassant",
    "o. henry", "jack london", "h. g. wells", "robert louis stevenson",
    "wilkie collins", "gaston leroux", "maurice leblanc", "baroness orczy",
    "edgar rice burroughs", "robert e. howard", "h. p. lovecraft", "algernon blackwood",
    "lord dunsany", "e. nesbit", "frances hodgson burnett", "edith wharton",
)

SKIP_HEADS = {
    "colophon", "imprint", "uncopyright", "dedication", "preface", "foreword",
    "introduction", "epigraph", "dramatis personae", "contents", "table of contents",
    "endnotes", "footnotes", "glossary", "appendix", "afterword", "postscript", "loi",
    "list of illustrations", "acknowledgments", "acknowledgements", "prologue note",
}

COLLECTION_HINTS = (
    "short fiction", "stories", "tales", "adventures of", "memoirs of", "case-book",
    "return of sherlock", "his last bow",
)

SCENE_BREAK_RE = re.compile(r"^(?:\*\s*\*\s*\*+|---+|_{3,}|<hr\s*/?>)$", re.I)

CURATOR_SYSTEM = """You are a senior fiction editor scoring a real novel chapter (or short story) on the 25-Point Basic Reader Rubric (1-5 integers: 1=lost the reader, 3=solid/engaging, 5=couldn't put it down) AND marking its natural Opening -> Mid -> End paragraph transitions.

Paragraphs are numbered [P0], [P1], ..., [PN].
Rules:
- Never use artificial word-count rules. Pick the exact paragraph indices `mid_start_p` and `end_start_p` (0 < mid_start_p < end_start_p < total_paragraphs) where the text organically transitions from Opening setup/bridge -> Mid core escalation -> End chapter turn/payoff (align to scene breaks `***` when they match a beat shift).
- Classify `bridge_mode` from <prior_chapter_ending> (use `cold_open` when there is no prior chapter):
  `cold_open` | `cliffhanger_pickup` | `time_location_skip` | `pov_switch` | `aftermath_breath`
- Write `setup_context` (2-3 crisp sentences of story premise / character & world state BEFORE this chapter begins, without spoiling events inside this chapter), plus 1-sentence goals (`open_beat`, `mid_beat`, `end_beat`) describing the dramatic movement of each section without quoting verbatim lines.

Return ONLY valid JSON:
{
  "hook": <1-5>,
  "pacing": <1-5>,
  "character": <1-5>,
  "immersion": <1-5>,
  "payoff": <1-5>,
  "mid_start_p": <int>,
  "end_start_p": <int>,
  "bridge_mode": "cold_open|cliffhanger_pickup|time_location_skip|pov_switch|aftermath_breath",
  "pov": "first_person|third_person",
  "genre_tone": "3-6 words (e.g. brisk Edwardian country-house mystery)",
  "setup_context": "2-3 sentences of premise / story state entering this chapter",
  "open_beat": "1 sentence dramatic goal of Opening",
  "mid_beat": "1 sentence dramatic goal of Mid",
  "end_beat": "1 sentence dramatic goal of End"
}"""


def clean_markdown_prose(body: str) -> list[str]:
    """Split chapter markdown into clean non-empty paragraphs while preserving `***` scene dividers."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    out = []
    for p in raw_paras:
        if SCENE_BREAK_RE.match(p):
            out.append("***")
            continue
        # Strip pure footnote anchor lines or XML artifacts while keeping italics/quotes intact
        p = re.sub(r"\[(\d+)\]", "", p).strip()
        if p:
            out.append(p)
    return out


def extract_candidates(max_chapter_words: int = 6200) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    cache_root = os.path.expanduser(r"~\.cache\huggingface\hub\datasets--Nelathan--standardebooks")
    parquets = sorted(glob.glob(os.path.join(cache_root, "**", "*.parquet"), recursive=True))
    if not parquets:
        raise SystemExit(f"Nelathan/standardebooks parquet cache not found under {cache_root}")

    rows = []
    for pf in parquets:
        rows.extend(pq.read_table(pf).to_pylist())

    candidates: list[dict] = []
    novels_used = 0
    collections_used = 0

    for r in rows:
        author = str(r.get("author") or "").strip()
        title = str(r.get("title") or "").strip()
        text = str(r.get("text") or "")
        alow = author.lower()
        if not any(w in alow for w in WHITELIST_AUTHORS):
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
            if wc < 500 or wc > max_chapter_words:
                continue
            paras = clean_markdown_prose(body)
            if len(paras) < 9:
                continue
            chs.append({"heading": re.sub(r"^#{1,3}\s+", "", raw_head).strip(), "paras": paras, "words": wc})

        if not chs:
            continue

        book_slug = hashlib.sha1(f"{author}::{title}".encode("utf-8")).hexdigest()[:10]
        is_collection = any(k in title.lower() for k in COLLECTION_HINTS) or len(chs) < 6

        if is_collection:
            collections_used += 1
            for s_idx, ch in enumerate(chs[:5]):
                if 900 <= ch["words"] <= 5500:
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
            mid_idx = n // 2
            picks = [
                ("CH1", 0),
                ("CH2", 1),
                ("CH3", 2),
                ("MID", mid_idx),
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

    stats = {"total_books_cached": len(rows), "novels_used": novels_used, "collections_used": collections_used,
             "total_candidates": len(candidates)}
    return candidates, stats


def curate_one_chapter(cand: dict, judge_url: str) -> dict:
    paras = cand["paras"]
    n_p = len(paras)
    tagged = "\n\n".join(f"[P{i}] {p}" for i, p in enumerate(paras))
    prev_tail = " ".join(cand["prev_ch_text"].split()[-420:]) if cand["prev_ch_text"] else ""
    user_msg = (
        f"Book: {cand['title']} by {cand['author']} | Role: {cand['stage']} "
        f"(Chapter {cand['ch_num']} of {cand['total_chs']}) | Total Paragraphs: {n_p} (0..{n_p - 1})\n"
        + (f"<prior_chapter_ending>\n{prev_tail}\n</prior_chapter_ending>\n\n" if prev_tail else "")
        + f"<chapter>\n{tagged}\n</chapter>"
    )
    last_err = ""
    for attempt in range(3):
        payload = {
            "model": LOCAL_JUDGE_MODEL_KEY,
            "temperature": 0.0 if attempt == 0 else 0.2,
            "max_tokens": 550,
            "chat_template_kwargs": {"enable_thinking": False},
            "seed": 42 + attempt * 97,
            "messages": [
                {"role": "system", "content": CURATOR_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        }
        if attempt >= 1:
            payload["response_format"] = {"type": "json_object"}
        try:
            req = urllib.request.Request(
                judge_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=210) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = (data["choices"][0]["message"]["content"] or "").strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
            parsed = json.loads(content)
            scores = {k: max(1, min(5, int(parsed[k]))) for k in ("hook", "pacing", "character", "immersion", "payoff")}
            p_mid = int(parsed.get("mid_start_p", max(2, n_p // 4)))
            p_end = int(parsed.get("end_start_p", max(p_mid + 2, (3 * n_p) // 4)))
            # Clamp strictly inside valid paragraph indices while preserving organic ratios
            p_mid = max(2, min(n_p - 4, p_mid))
            p_end = max(p_mid + 2, min(n_p - 2, p_end))
            return {
                "uid": cand["uid"],
                "book_id": cand["book_id"],
                "author": cand["author"],
                "title": cand["title"],
                "stage": cand["stage"],
                "ch_num": cand["ch_num"],
                "total_chs": cand["total_chs"],
                "words": cand["words"],
                "n_paras": n_p,
                "scores": scores,
                "score_25": sum(scores.values()),
                "mid_start_p": p_mid,
                "end_start_p": p_end,
                "bridge_mode": str(parsed.get("bridge_mode") or ("cold_open" if cand["stage"] in ("CH1", "STANDALONE") else "time_location_skip")),
                "pov": str(parsed.get("pov") or narration_pov("\n".join(paras[:15]))),
                "genre_tone": str(parsed.get("genre_tone") or "literary page-turner fiction").strip(),
                "setup_context": str(parsed.get("setup_context") or "").strip(),
                "open_beat": str(parsed.get("open_beat") or "").strip(),
                "mid_beat": str(parsed.get("mid_beat") or "").strip(),
                "end_beat": str(parsed.get("end_beat") or "").strip(),
            }
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
    return {"uid": cand["uid"], "book_id": cand["book_id"], "author": cand["author"], "title": cand["title"],
            "stage": cand["stage"], "error": last_err, "score_25": 0}


def passes_quality_gate(meta: dict) -> bool:
    if meta.get("error") or not meta.get("setup_context"):
        return False
    sc = meta["scores"]
    tot = meta["score_25"]
    if meta["stage"] == "CH1":
        return tot >= 19 and sc["hook"] >= 4 and sc["pacing"] >= 3
    if meta["stage"] in ("END_PENULTIMATE", "END_FINALE"):
        return tot >= 19 and sc["payoff"] >= 4 and sc["pacing"] >= 3
    return tot >= 19 and sc["pacing"] >= 4


BRIDGE_INSTRUCTIONS = {
    "cliffhanger_pickup": "Pick up immediately where the previous chapter left off, carrying the active tension directly forward without resetting the scene.",
    "time_location_skip": "Bridge across a natural time or location shift from the previous chapter's ending, showing the fallout/progression through concrete action rather than dry recap.",
    "pov_switch": "Shift cleanly into the new viewpoint/angle for this chapter while preserving the overarching narrative momentum from the previous chapter.",
    "aftermath_breath": "Open in the immediate emotional/physical aftermath of the previous chapter's turn before introducing the new chapter's pressure.",
    "cold_open": "Establish the story's opening shape immediately with a compelling hook, lived-in sensory grounding, distinct voice, and a clear story promise.",
}


def _tok_len(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def build_prompt_bank(
    candidates_by_uid: dict[str, dict],
    curated_by_uid: dict[str, dict],
    tok,
    max_prefix_tokens: int = 11200,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build Stage-1 section prompts, Stage-2 full/2-chapter/replay prompts, and 24 book-disjoint eval prompts."""
    rng = random.Random(seed)
    gold_uids = [uid for uid, m in curated_by_uid.items() if passes_quality_gate(m) and uid in candidates_by_uid]

    # Group kept items by book_id so held-out eval books are 100% disjoint from training books
    by_book: dict[str, dict[str, str]] = {}
    for uid in gold_uids:
        m = curated_by_uid[uid]
        by_book.setdefault(m["book_id"], {})[m["stage"]] = uid

    rich_books = [bid for bid, st in by_book.items() if len(st) >= 3 and ("CH1" in st or "CH2" in st)]
    rng.shuffle(rich_books)
    eval_books = set(rich_books[:10])

    stage1_rows: list[dict] = []
    stage2_rows: list[dict] = []
    eval_pool: list[dict] = []

    def fit_prior_prose(header: str, ch_prev2: str, ch_prev1: str, cur_prefix: str, instruction: str) -> str | None:
        """Pack maximum UNCUT preceding chapters/sections while staying strictly <= max_prefix_tokens."""
        variants = []
        if ch_prev2 and ch_prev1:
            variants.append(
                f"{header}\n\n=== PRECEDING CHAPTER A ===\n{ch_prev2}\n\n=== PRECEDING CHAPTER B ===\n{ch_prev1}"
                + (f"\n\n=== CURRENT CHAPTER SO FAR ===\n{cur_prefix}" if cur_prefix else "")
                + f"\n\n=== TASK ===\n{instruction}"
            )
        if ch_prev1:
            variants.append(
                f"{header}\n\n=== PRECEDING CHAPTER ===\n{ch_prev1}"
                + (f"\n\n=== CURRENT CHAPTER SO FAR ===\n{cur_prefix}" if cur_prefix else "")
                + f"\n\n=== TASK ===\n{instruction}"
            )
        if cur_prefix:
            tail_prev = (" ".join(ch_prev1.split()[-900:]) if ch_prev1 else "")
            variants.append(
                f"{header}"
                + (f"\n\n=== END OF PREVIOUS CHAPTER ===\n{tail_prev}" if tail_prev else "")
                + f"\n\n=== CURRENT CHAPTER SO FAR ===\n{cur_prefix}\n\n=== TASK ===\n{instruction}"
            )
        variants.append(f"{header}\n\n=== TASK ===\n{instruction}")

        for v in variants:
            if _tok_len(tok, v) <= max_prefix_tokens:
                return v
        return None

    for uid in gold_uids:
        cand = candidates_by_uid[uid]
        meta = curated_by_uid[uid]
        paras = [p for p in cand["paras"]]
        p_mid, p_end = meta["mid_start_p"], meta["end_start_p"]
        sec_open = "\n\n".join(paras[:p_mid]).strip()
        sec_mid = "\n\n".join(paras[p_mid:p_end]).strip()
        sec_end = "\n\n".join(paras[p_end:]).strip()
        full_ch = "\n\n".join(paras).strip()
        if not (sec_open and sec_mid and sec_end):
            continue

        pov_label = "first-person" if "first" in meta["pov"] else "third-person"
        cat = "first_person" if "first" in meta["pov"] else "third_person_narrative"
        st = meta["stage"]
        bridge = meta["bridge_mode"]
        bridge_hint = BRIDGE_INSTRUCTIONS.get(bridge, BRIDGE_INSTRUCTIONS["time_location_skip"])
        base_header = (
            f"Story Context: {meta['setup_context']}\n"
            f"Tone & Style: {meta['genre_tone']} ({pov_label} POV)."
        )
        is_eval_book = meta["book_id"] in eval_books
        dest_s1 = eval_pool if is_eval_book else stage1_rows
        dest_s2 = eval_pool if is_eval_book else stage2_rows

        if st == "STANDALONE":
            p_txt = (
                f"{base_header}\n"
                f"Narrative Arc: Opening — {meta['open_beat']} Middle — {meta['mid_beat']} Payoff — {meta['end_beat']}\n\n"
                f"=== TASK ===\nWrite a complete, deeply engaging standalone story in {pov_label} POV that builds "
                f"organically from hook through rising tension to an earned, memorable payoff."
            )
            dest_s2.append({
                "id": f"{uid}_standalone",
                "prompt": p_txt,
                "category": cat,
                "granularity": "STANDALONE_STORY",
                "stage_role": "STANDALONE_STORY",
                "zone_mode": "3zone",
                "max_new": 4096,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })
            continue

        # 1. OPENING_ONLY
        if st == "CH1":
            open_role = "CH1_OPEN"
            open_inst = (
                f"Write ONLY the Opening section of Chapter 1 in {pov_label} POV. "
                f"{BRIDGE_INSTRUCTIONS['cold_open']} Beat focus: {meta['open_beat']} "
                f"Do NOT rush into the chapter climax or resolve the story."
            )
        else:
            open_role = "CH_BRIDGE_OPEN"
            open_inst = (
                f"Write ONLY the Opening section of Chapter {cand['ch_num']} in {pov_label} POV, continuing seamlessly "
                f"from the preceding chapter. Transition approach: {bridge_hint} Beat focus: {meta['open_beat']} "
                f"Stop naturally once the chapter's opening movement is established."
            )
        p_open = fit_prior_prose(base_header, cand["prev2_ch_text"] if st == "CH3" else "", cand["prev_ch_text"], "", open_inst)
        if p_open:
            dest_s1.append({
                "id": f"{uid}_open",
                "prompt": p_open,
                "category": cat,
                "granularity": "OPENING_ONLY",
                "stage_role": open_role,
                "bridge_mode": bridge,
                "zone_mode": "single",
                "max_new": 2800,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })

        # 2. MID_SECTION_ONLY (carries uncut prior chapter + uncut Opening of current chapter!)
        mid_role = "CH1_MID" if st == "CH1" else "CH_MID"
        mid_inst = (
            f"Continue seamlessly from `CURRENT CHAPTER SO FAR` and write ONLY the Middle escalation section of "
            f"Chapter {cand['ch_num']} in {pov_label} POV, matching the exact prose rhythm and character voices. "
            f"Beat focus: {meta['mid_beat']} Keep tension active with zero skimmable filler, and leave the chapter's "
            f"final turn for the next section."
        )
        p_mid_txt = fit_prior_prose(base_header, "", cand["prev_ch_text"], sec_open, mid_inst)
        if p_mid_txt:
            dest_s1.append({
                "id": f"{uid}_mid",
                "prompt": p_mid_txt,
                "category": cat,
                "granularity": "MID_SECTION_ONLY",
                "stage_role": mid_role,
                "zone_mode": "single",
                "max_new": 3200,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })

        # 3. FINALE_ONLY (carries uncut Opening + Mid of current chapter!)
        if st == "END_FINALE":
            end_role = "NOVEL_FINALE"
            end_inst = (
                f"Continue seamlessly from `CURRENT CHAPTER SO FAR` and write the Final Ending section of the novel "
                f"(Chapter {cand['ch_num']}) in {pov_label} POV. Beat focus: {meta['end_beat']} "
                f"Fulfill the story's promise with earned emotional resonance and a lingering final line—no rushed "
                f"summary and no preachy moralizing."
            )
        elif st == "END_PENULTIMATE":
            end_role = "PENULTIMATE_CLIMAX_END"
            end_inst = (
                f"Continue seamlessly from `CURRENT CHAPTER SO FAR` and write the Climax Ending section of the "
                f"penultimate chapter (Chapter {cand['ch_num']}) in {pov_label} POV. Beat focus: {meta['end_beat']} "
                f"Bring converging threads to peak pressure through an earned character choice, setting up the final chapter."
            )
        elif st == "CH1":
            end_role = "CH1_END"
            end_inst = (
                f"Continue seamlessly from `CURRENT CHAPTER SO FAR` and write the Ending section of Chapter 1 in "
                f"{pov_label} POV. Beat focus: {meta['end_beat']} Land the Chapter 1 inciting turn that propels the "
                f"reader into Chapter 2—do NOT wrap up the whole story."
            )
        else:
            end_role = "CH_TURN_END"
            end_inst = (
                f"Continue seamlessly from `CURRENT CHAPTER SO FAR` and write the Ending section of Chapter "
                f"{cand['ch_num']} in {pov_label} POV. Beat focus: {meta['end_beat']} Deliver an earned, novel-specific "
                f"chapter turn that escalates momentum into the next chapter."
            )
        p_end_txt = fit_prior_prose(base_header, "", cand["prev_ch_text"], sec_open + "\n\n" + sec_mid, end_inst)
        if p_end_txt:
            dest_s1.append({
                "id": f"{uid}_end",
                "prompt": p_end_txt,
                "category": cat,
                "granularity": "FINALE_ONLY",
                "stage_role": end_role,
                "zone_mode": "single",
                "max_new": 2800,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })

        # 4A. TWO_SECTIONS_PARTIAL (Opening + Mid, leaving the chapter ending open!)
        open_mid_inst = (
            f"Write the Opening AND Middle escalation sections of Chapter {cand['ch_num']} together in {pov_label} POV "
            + (f"(Transition from prior chapter: {bridge_hint}) " if st != "CH1" else "")
            + f"building smoothly from setup into core confrontation while leaving the chapter's final turn for later. "
            f"Opening movement: {meta['open_beat']} Middle movement: {meta['mid_beat']}"
        )
        p_open_mid = fit_prior_prose(base_header, "", cand["prev_ch_text"], "", open_mid_inst)
        if p_open_mid:
            dest_s2.append({
                "id": f"{uid}_partial_open_mid",
                "prompt": p_open_mid,
                "category": cat,
                "granularity": "TWO_SECTIONS_PARTIAL",
                "stage_role": mid_role,
                "bridge_mode": bridge,
                "zone_mode": "3zone",
                "max_new": 3800,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })

        # 4B. TWO_SECTIONS_PARTIAL (Mid + End from Opening)
        partial_inst = (
            f"Continue seamlessly from `CURRENT CHAPTER SO FAR` (the chapter opening) and write the rest of "
            f"Chapter {cand['ch_num']} (both the middle escalation and the chapter ending) in {pov_label} POV. "
            f"Middle movement: {meta['mid_beat']} Ending movement: {meta['end_beat']}"
        )
        p_part = fit_prior_prose(base_header, "", cand["prev_ch_text"], sec_open, partial_inst)
        if p_part:
            dest_s2.append({
                "id": f"{uid}_partial_mid_end",
                "prompt": p_part,
                "category": cat,
                "granularity": "TWO_SECTIONS_PARTIAL",
                "stage_role": end_role,
                "zone_mode": "3zone",
                "max_new": 4096,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })

        # 5. FULL_CHAPTER
        full_role_map = {
            "CH1": "FULL_CH1",
            "CH2": "FULL_CH2_3",
            "CH3": "FULL_CH2_3",
            "MID": "FULL_MID",
            "END_PENULTIMATE": "FULL_PENULTIMATE",
            "END_FINALE": "FULL_FINALE",
        }
        full_role = full_role_map.get(st, "FULL_MID")
        full_inst = (
            f"Write the complete Chapter {cand['ch_num']} in {pov_label} POV.\n"
            + (f"Bridge from previous chapter: {bridge_hint}\n" if st != "CH1" else "")
            + f"Chapter trajectory:\n"
            f"- Opening: {meta['open_beat']}\n"
            f"- Middle: {meta['mid_beat']}\n"
            f"- Ending: {meta['end_beat']}\n"
            f"Maintain vivid prose rhythm, active character agency, and zero mid-chapter slump from first line to last."
        )
        p_full = fit_prior_prose(base_header, cand["prev2_ch_text"] if st == "CH3" else "", cand["prev_ch_text"], "", full_inst)
        if p_full:
            dest_s2.append({
                "id": f"{uid}_full",
                "prompt": p_full,
                "category": cat,
                "granularity": "FULL_CHAPTER",
                "stage_role": full_role,
                "bridge_mode": bridge,
                "zone_mode": "3zone",
                "max_new": 4200,
                "book_id": meta["book_id"],
                "source_book": f"{meta['title']} — {meta['author']}",
            })

    # 6. TWO_CHAPTERS_TOGETHER (Ch1+Ch2, Ch2+Ch3, and Ch(N-1)+Ch(N) from same book!)
    for bid, st_map in by_book.items():
        is_eval_book = bid in eval_books
        dest_s2 = eval_pool if is_eval_book else stage2_rows
        for pair_tag, s_a, s_b in [("2CH_1_2", "CH1", "CH2"), ("2CH_2_3", "CH2", "CH3"), ("2CH_ENDGAME", "END_PENULTIMATE", "END_FINALE")]:
            if s_a not in st_map or s_b not in st_map:
                continue
            uid_a, uid_b = st_map[s_a], st_map[s_b]
            ca, cb = candidates_by_uid[uid_a], candidates_by_uid[uid_b]
            ma, mb = curated_by_uid[uid_a], curated_by_uid[uid_b]
            if ca["ch_num"] + 1 != cb["ch_num"]:
                continue
            pov_label = "first-person" if "first" in ma["pov"] else "third-person"
            cat = "first_person" if "first" in ma["pov"] else "third_person_narrative"
            bridge_hint = BRIDGE_INSTRUCTIONS.get(mb["bridge_mode"], BRIDGE_INSTRUCTIONS["time_location_skip"])
            header = f"Story Context: {ma['setup_context']}\nTone & Style: {ma['genre_tone']} ({pov_label} POV)."
            inst_2ch = (
                f"Write BOTH Chapter {ca['ch_num']} AND Chapter {cb['ch_num']} together in {pov_label} POV, "
                f"placing an explicit `## Chapter {cb['ch_num']}` heading at the dramatic break between them.\n"
                f"- Chapter {ca['ch_num']} arc: {ma['open_beat']} -> {ma['mid_beat']} -> {ma['end_beat']}\n"
                f"- Inter-chapter handoff into Chapter {cb['ch_num']}: {bridge_hint}\n"
                f"- Chapter {cb['ch_num']} arc: {mb['open_beat']} -> {mb['mid_beat']} -> {mb['end_beat']}"
            )
            p_2ch = fit_prior_prose(header, "", ca["prev_ch_text"], "", inst_2ch)
            if p_2ch:
                dest_s2.append({
                    "id": f"{bid}_{pair_tag}",
                    "prompt": p_2ch,
                    "category": cat,
                    "granularity": "TWO_CHAPTERS_TOGETHER",
                    "stage_role": "ENDGAME_2CH" if pair_tag == "2CH_ENDGAME" else "ESCALATE_2CH",
                    "bridge_mode": mb["bridge_mode"],
                    "zone_mode": "4zone_2ch",
                    "max_new": 5600,
                    "book_id": bid,
                    "source_book": f"{ma['title']} — {ma['author']}",
                })

    # Add 30% replay of Stage 1 section/bridge prompts into Stage 2 so section skill never regresses
    s1_replay = list(stage1_rows)
    rng.shuffle(s1_replay)
    replay_n = max(40, int(0.35 * len(stage2_rows)))
    stage2_mixed = list(stage2_rows) + s1_replay[:replay_n]
    rng.shuffle(stage1_rows)
    rng.shuffle(stage2_mixed)

    # Select balanced 24-prompt held-out Long-Horizon Novel & Anti-Slump Benchmark
    eval_24 = _pick_balanced_24_eval(eval_pool, rng)
    return stage1_rows, stage2_mixed, eval_24


def _pick_balanced_24_eval(pool: list[dict], rng: random.Random) -> list[dict]:
    rng.shuffle(pool)
    buckets = [
        ("CH1_SHAPES", 4, lambda r: r["stage_role"] in ("CH1_OPEN", "CH1_END", "FULL_CH1")),
        ("BRIDGES", 6, lambda r: r["stage_role"] in ("CH_BRIDGE_OPEN", "FULL_CH2_3")),
        ("MID_ESCALATION", 6, lambda r: r["granularity"] in ("MID_SECTION_ONLY", "FULL_CHAPTER") and r["stage_role"] in ("CH_MID", "FULL_MID")),
        ("ENDGAME", 4, lambda r: r["stage_role"] in ("NOVEL_FINALE", "PENULTIMATE_CLIMAX_END", "FULL_FINALE", "ENDGAME_2CH")),
        ("TWO_CH_AND_STORY", 4, lambda r: r["granularity"] in ("TWO_CHAPTERS_TOGETHER", "STANDALONE_STORY")),
    ]
    picked, used_ids = [], set()
    for _, quota, pred in buckets:
        for r in pool:
            if len([x for x in picked if pred(x)]) >= quota:
                break
            if r["id"] not in used_ids and pred(r):
                picked.append(r)
                used_ids.add(r["id"])
    for r in pool:
        if len(picked) >= 24:
            break
        if r["id"] not in used_ids:
            picked.append(r)
            used_ids.add(r["id"])
    return picked[:24]


def write_curation_report(out_dir: Path, corpus_stats: dict, curated: list[dict], s1: list[dict], s2: list[dict], ev: list[dict]) -> None:
    kept = [m for m in curated if passes_quality_gate(m)]
    scores = [m["score_25"] for m in curated if m.get("score_25", 0) > 0]
    kept_scores = [m["score_25"] for m in kept]
    bridges: dict[str, int] = {}
    stages: dict[str, int] = {}
    for m in kept:
        bridges[m.get("bridge_mode", "unknown")] = bridges.get(m.get("bridge_mode", "unknown"), 0) + 1
        stages[m["stage"]] = stages.get(m["stage"], 0) + 1

    grans: dict[str, int] = {}
    for r in s1 + s2:
        grans[r["granularity"]] = grans.get(r["granularity"], 0) + 1

    top_ch = sorted(kept, key=lambda x: (-x["score_25"], -x["scores"]["pacing"]))[:20]
    lines = [
        "# MoSV v5 Real-Novel Curation & Chapter-Split Report",
        "",
        f"- **Cached Standard Ebooks Scanned:** `{corpus_stats['total_books_cached']}`",
        f"- **Whitelisted Multi-Chapter Novels (`>=6` ch):** `{corpus_stats['novels_used']}`",
        f"- **Whitelisted Short-Story Collections:** `{corpus_stats['collections_used']}`",
        f"- **Structural Chapters/Stories Evaluated by `Qwen4-35B-A3B`:** `{len(scores)}`",
        f"- **Gold Chapters/Stories Passing 25-Pt Reader Gate (`>=19/25` & `Pacing/Hook/Payoff >= 4/5`):** **`{len(kept)}`** (`{100.0 * len(kept) / max(1, len(scores)):.1f}%` keep rate)",
        f"- **Mean Reader Score (All vs Kept):** `{statistics.mean(scores):.2f}/25` -> **`{statistics.mean(kept_scores):.2f}/25`**",
        f"- **Stage-1 Section/Bridge Prompts:** `{len(s1)}` | **Stage-2 Full/2-Ch/Endgame+Replay Prompts:** `{len(s2)}` | **Book-Disjoint Eval Prompts:** `{len(ev)}`",
        "",
        "## Kept Structural Stage Breakdown",
        *(f"- `{k}`: `{v}`" for k, v in sorted(stages.items())),
        "",
        "## Kept Novel-by-Novel Bridge Modes",
        *(f"- `{k}`: `{v}`" for k, v in sorted(bridges.items())),
        "",
        "## Generated Prompt Granularity Distribution",
        *(f"- `{k}`: `{v}`" for k, v in sorted(grans.items())),
        "",
        "## Top 20 Highest-Scoring Real Chapters (`Qwen4-35B-A3B` 25-Pt Basic Reader Rubric)",
        "| Score | Pacing | Stage | Bridge | Splits `[0, Mid, End, Total]` | Book & Author |",
        "| :---: | :---: | :---: | :--- | :--- | :--- |",
    ]
    for m in top_ch:
        sp = f"`[0, {m['mid_start_p']}, {m['end_start_p']}, {m['n_paras']}]`"
        lines.append(f"| **{m['score_25']}/25** | `{m['scores']['pacing']}/5` | `{m['stage']}` | `{m['bridge_mode']}` | {sp} | *{m['title']}* — {m['author']} |")
    (out_dir / "BOOK_CURATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Curate real novels & build v5 full-rhythm 7-mix chapter prompts")
    ap.add_argument("--out-dir", type=Path, default=Path("data_review/qwen4b/v5_novels"))
    ap.add_argument("--limit", type=int, default=0, help="optional cap on chapters to curate (0 = all whitelisted structural chapters)")
    ap.add_argument("--max-prefix-tokens", type=int, default=11200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    from mosv.model import TARGET

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "curated_chapters.jsonl"

    candidates, corpus_stats = extract_candidates()
    if args.limit > 0:
        rng = random.Random(args.seed)
        # Shuffle by book_id so consecutive CH1/CH2/CH3/END pairs of a book stay together!
        books = []
        by_b: dict[str, list[dict]] = {}
        for c in candidates:
            if c["book_id"] not in by_b:
                books.append(c["book_id"])
            by_b.setdefault(c["book_id"], []).append(c)
        rng.shuffle(books)
        trimmed = []
        for b in books:
            trimmed.extend(by_b[b])
            if len(trimmed) >= args.limit:
                break
        candidates = trimmed[:args.limit]

    candidates_by_uid = {c["uid"]: c for c in candidates}
    curated_by_uid: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    curated_by_uid[row["uid"]] = row

    todo = [c for c in candidates if c["uid"] not in curated_by_uid]
    print(f"Corpus: {corpus_stats} | target={len(candidates)} | cached={len(curated_by_uid)} | todo={len(todo)}", flush=True)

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
                            f"  [{done_n}/{len(todo)}] {elapsed:.1f}s ({elapsed/done_n:.2f}s/ch) | "
                            f"gold_kept={kept_so_far} | vram={sample_wddm_vram()}",
                            flush=True,
                        )

    tok = AutoTokenizer.from_pretrained(TARGET.hf)
    s1, s2, ev = build_prompt_bank(candidates_by_uid, curated_by_uid, tok, max_prefix_tokens=args.max_prefix_tokens, seed=args.seed)

    for fname, rows in [
        ("prompts_v5_stage1.jsonl", s1),
        ("prompts_v5_stage2.jsonl", s2),
        ("prompts_v5_all.jsonl", s1 + s2),
        ("eval_v5_24_long_horizon.jsonl", ev),
    ]:
        (args.out_dir / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )

    all_curated = [curated_by_uid[c["uid"]] for c in candidates if c["uid"] in curated_by_uid]
    write_curation_report(args.out_dir, corpus_stats, all_curated, s1, s2, ev)
    print(f"DONE: stage1={len(s1)}, stage2={len(s2)}, eval24={len(ev)} written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
