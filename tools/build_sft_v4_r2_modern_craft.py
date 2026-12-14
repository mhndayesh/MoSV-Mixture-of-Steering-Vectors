"""Build a balanced, cliché-filtered ~8,000-row Round-2 dataset for SFT-v4:
  1. ~2,500 human modern stories (sci-fi, drama, thriller, fantasy) from euclaise/writingprompts
     (filtered: 400-2500 words, stripped of [WP]/Edit: noise, v6_habit_penalty <= 0.15)
  2. ~1,500 human writing-craft & step-by-step methods Q&A from local writing_stackexchange_craft.jsonl
     (top-voted answers on world-building, plot, pacing, character, dialogue)
  3. ~1,000 step-by-step story-planning -> writing examples from HF reasoning creative-writing datasets
     (strictly filtered for v6_habit_penalty <= 0.15, converted to clean step-by-step plan + story format
      without raw <think> tags so non-thinking Qwen3 learns structured planning cleanly!)
  4. ~1,000 local curated modern/sci-fi/drama/short-story rows (cliché-filtered wildchat_clean_q9+
     + sci-fi/horror/drama/short-story slice of sft_creative_human_eq70)
  5. ~2,000 stratified novel-chapter replay rows from v8_length_aware (length-budgeted long chapters!)

Outputs:
  data_review/qwen4b/sft_v4_r2_modern_craft/train_r2_modern_craft.jsonl
  data_review/qwen4b/sft_v4_r2_modern_craft/build_stats.json
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mosv.reward_writing import v6_habit_penalty

OUT_DIR = ROOT / "data_review" / "qwen4b" / "sft_v4_r2_modern_craft"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CREATIVE_ROOT = Path(r"c:\projects\ll steering  playground\creative data")
SE_CRAFT = CREATIVE_ROOT / "archive" / "v2_suite" / "4_rubric_and_craft_knowledge" / "writing_stackexchange_craft.jsonl"
V2_SFT = CREATIVE_ROOT / "archive" / "v2_suite" / "2_sft_prompt_response" / "sft_all.jsonl"
EQ70_SFT = CREATIVE_ROOT / "v4_suite" / "2_sft" / "sft_creative_human_eq70.jsonl"
V8_STAGE1 = ROOT / "data_review" / "qwen4b" / "v8_length_aware" / "prompts_v8_stage1.jsonl"
V8_STAGE2 = ROOT / "data_review" / "qwen4b" / "v8_length_aware" / "prompts_v8_stage2.jsonl"


def clean_wp_prompt(p: str) -> str:
    p = re.sub(r"^\s*\[[^\]]{1,8}\]\s*", "", p).strip()
    p = re.sub(r"\s+", " ", p)
    return p


def clean_wp_story(s: str) -> str:
    # Fix Reddit WritingPrompts spacing artifacts ("<newline>" or spaced punctuation)
    s = s.replace("<newline>", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    # Remove trailing Reddit edits / subreddit plugs
    s = re.sub(r"(?is)\n+(?:edit\s*\d*\s*:|thanks for reading|check out r/|/r/\w+|part \d+ (?:here|coming soon)).*$", "", s)
    return s.strip()


def load_writingprompts(target_n: int = 2500, seed: int = 42) -> list[dict]:
    from datasets import load_dataset
    print("[1/5] Loading human modern stories from euclaise/writingprompts...", flush=True)
    ds = load_dataset("euclaise/writingprompts", split="train", streaming=True)
    rng = random.Random(seed)
    cands = []
    seen = 0
    for row in ds:
        seen += 1
        if seen > 40000 or len(cands) >= target_n * 3:
            break
        p = clean_wp_prompt(str(row.get("prompt", "")))
        s = clean_wp_story(str(row.get("story", "")))
        if len(p) < 25 or len(p) > 400:
            continue
        words = s.split()
        if not (400 <= len(words) <= 2500):
            continue
        # Reject heavy Reddit spacing artifacts like " . " or " , "
        if s.count(" . ") > 3 or s.count(" , ") > 5:
            continue
        hab, _, _ = v6_habit_penalty(s)
        if hab > 0.15:
            continue
        cands.append({
            "id": f"wp_{seen}",
            "prompt": f"Write a complete, vivid story based on this premise:\n\n{p}",
            "reference": s,
            "category": "modern_human_wp",
            "granularity": "standalone_story",
        })
    rng.shuffle(cands)
    picked = cands[:target_n]
    print(f"  -> kept {len(picked)} / {len(cands)} clean human WritingPrompts (scanned {seen})", flush=True)
    return picked


def load_se_craft(target_n: int = 1500, seed: int = 42) -> list[dict]:
    print("[2/5] Loading human writing-craft & methods Q&A from writing_stackexchange_craft.jsonl...", flush=True)
    rng = random.Random(seed)
    rows = []
    with open(SE_CRAFT, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            title = (r.get("title") or "").strip()
            q = (r.get("question") or "").strip()
            top_ans = r.get("top_answers") or []
            if not top_ans:
                continue
            # Pick highest-scoring answer
            best = max(top_ans, key=lambda a: a.get("score", 0) if isinstance(a, dict) else 0)
            ans_txt = (best.get("body") or best.get("text") or best.get("answer") or "") if isinstance(best, dict) else str(best)
            ans_txt = re.sub(r"\n{3,}", "\n\n", ans_txt.strip())
            w = len(ans_txt.split())
            if not (150 <= w <= 1500):
                continue
            prompt = f"Writing Craft Question: {title}\n\n{q[:1200]}"
            rows.append({
                "id": f"se_craft_{r.get('question_id', i)}",
                "prompt": prompt,
                "reference": ans_txt,
                "category": f"craft_{r.get('primary_capability', 'general')}",
                "granularity": "craft_method",
            })
    rng.shuffle(rows)
    picked = rows[:target_n]
    print(f"  -> kept {len(picked)} / {len(rows)} human Writing StackExchange craft guides", flush=True)
    return picked


def load_plan_and_write(target_n: int = 1000, seed: int = 42) -> list[dict]:
    from datasets import load_dataset
    print("[3/5] Loading step-by-step planning -> writing examples from HF...", flush=True)
    rng = random.Random(seed)
    cands = []
    for ds_name in ("marcuscedricridia/Qwill-RP-CreativeWriting-Reasoning", "rekrek/reasoning-engaging-story"):
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
        except Exception as e:
            print(f"  skip {ds_name}: {e}", flush=True)
            continue
        seen = 0
        for row in ds:
            seen += 1
            if seen > 6000 or len(cands) >= target_n * 2:
                break
            # Extract user prompt and assistant response (supports messages or prompt/response)
            p_txt, a_txt = "", ""
            if "messages" in row and isinstance(row["messages"], list):
                for m in row["messages"]:
                    if m.get("role") == "user" and not p_txt:
                        p_txt = str(m.get("content", "")).strip()
                    elif m.get("role") == "assistant":
                        a_txt = str(m.get("content", "")).strip()
            elif "conversations" in row and isinstance(row["conversations"], list):
                for m in row["conversations"]:
                    frm = m.get("from", "")
                    if frm in ("human", "user") and not p_txt:
                        p_txt = str(m.get("value", "")).strip()
                    elif frm in ("gpt", "assistant"):
                        a_txt = str(m.get("value", "")).strip()
            else:
                p_txt = str(row.get("prompt") or row.get("instruction") or "").strip()
                think = str(row.get("reasoning") or row.get("thought") or "").strip()
                story = str(row.get("response") or row.get("story") or row.get("output") or "").strip()
                if think and story:
                    a_txt = f"<think>{think}</think>\n{story}"
                else:
                    a_txt = story

            if not p_txt or not a_txt:
                continue

            # Convert <think>...</think> into explicit visible Step-by-Step Story Plan + Story
            m_th = re.search(r"<think>(.*?)</think>(.*)", a_txt, flags=re.S)
            if not m_th:
                continue
            plan_txt = m_th.group(1).strip()
            story_txt = re.sub(r"</?answer>", "", m_th.group(2)).strip()
            if not (100 <= len(plan_txt.split()) <= 600) or not (300 <= len(story_txt.split()) <= 2500):
                continue
            hab, _, _ = v6_habit_penalty(story_txt)
            if hab > 0.15:
                continue
            prompt_framed = (
                f"First briefly outline your story plan (core premise, world rules, characters, and arc), "
                f"then write the full story:\n\n{p_txt[:1000]}"
            )
            ref_framed = f"### Story Plan\n{plan_txt}\n\n### Story\n{story_txt}"
            cands.append({
                "id": f"plan_{ds_name.split('/')[-1][:8]}_{seen}",
                "prompt": prompt_framed,
                "reference": ref_framed,
                "category": "plan_and_write",
                "granularity": "step_by_step_story",
            })
        print(f"  -> {ds_name}: scanned {seen}, total cands={len(cands)}", flush=True)
        if len(cands) >= target_n:
            break
    rng.shuffle(cands)
    picked = cands[:target_n]
    print(f"  -> kept {len(picked)} cliché-free step-by-step Plan -> Story examples", flush=True)
    return picked


def load_local_modern(target_n: int = 1000, seed: int = 42) -> list[dict]:
    print("[4/5] Loading cliché-filtered local modern world-building & sci-fi/drama rows...", flush=True)
    rng = random.Random(seed)
    rows = []
    # Cliché-filtered wildchat_clean_q9+
    with open(V2_SFT, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") != "wildchat_clean_q9+":
                continue
            ans = (r.get("answer") or "").strip()
            if len(ans.split()) < 200:
                continue
            hab, _, _ = v6_habit_penalty(ans)
            if hab > 0.10:
                continue
            rows.append({
                "id": f"wc_{r.get('id', len(rows))}",
                "prompt": r["prompt"],
                "reference": ans,
                "category": f"modern_{r.get('task_type', 'world')}",
                "granularity": "modern_standalone",
            })
    # Sci-fi / horror / drama / short-story slice from eq70
    want_types = {"scifi_fantasy", "horror", "mystery_thriller", "humor", "literary_fiction"}
    want_forms = {"short story", "opening chapter"}
    with open(EQ70_SFT, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task_type") in want_types or r.get("form") in want_forms:
                ans = (r.get("response") or "").strip()
                if len(ans.split()) < 200:
                    continue
                hab, _, _ = v6_habit_penalty(ans)
                if hab > 0.15:
                    continue
                rows.append({
                    "id": f"eq70_{r.get('id', len(rows))}",
                    "prompt": r["prompt"],
                    "reference": ans,
                    "category": f"eq70_{r.get('task_type', 'fiction')}",
                    "granularity": r.get("form", "scene"),
                })
    rng.shuffle(rows)
    picked = rows[:target_n]
    print(f"  -> kept {len(picked)} / {len(rows)} local modern/sci-fi/drama rows", flush=True)
    return picked


def load_novel_replay(target_n: int = 2000, seed: int = 42) -> list[dict]:
    print("[5/5] Loading stratified length-aware novel replay from v8_length_aware...", flush=True)
    rng = random.Random(seed)
    s1 = [json.loads(l) for l in open(V8_STAGE1, encoding="utf-8") if l.strip()]
    s2 = [json.loads(l) for l in open(V8_STAGE2, encoding="utf-8") if l.strip()]
    rng.shuffle(s1)
    rng.shuffle(s2)
    picked = s1[: target_n // 2] + s2[: target_n - target_n // 2]
    print(f"  -> kept {len(picked)} stratified v8 length-aware novel chapters", flush=True)
    return picked


def main() -> None:
    parts = {
        "human_writingprompts": load_writingprompts(2500),
        "human_se_craft": load_se_craft(1500),
        "plan_and_write": load_plan_and_write(1000),
        "local_modern_scifi_drama": load_local_modern(1000),
        "v8_novel_replay": load_novel_replay(2000),
    }
    all_rows = []
    for lst in parts.values():
        all_rows.extend(lst)
    random.Random(42).shuffle(all_rows)

    out_jsonl = OUT_DIR / "train_r2_modern_craft.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_rows": len(all_rows),
        "breakdown": {k: len(v) for k, v in parts.items()},
        "output": str(out_jsonl),
    }
    (OUT_DIR / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== BUILD COMPLETE ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
