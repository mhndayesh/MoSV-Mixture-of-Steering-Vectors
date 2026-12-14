"""MoSV v5 24-Prompt Multi-Chapter Rhythm & Anti-Slump Benchmark (40-Pt Advanced Reader Rubric + 3-Zone Slump Check).

Evaluates a candidate MoSV GGUF head-to-head against cached Base (and optionally v4) on the 24 book-disjoint
multi-chapter prompts (`data_review/qwen4b/v5_novels/eval_v5_24_long_horizon.jsonl`) using:
  1. All 8 dimensions of the user's 40-Point Advanced Reader Rubric (1-5 integers each -> /40, scaled /100 too)
  2. Independent 1-5 scores on Zone 1 (Opening), Zone 2 (Middle), and Zone 3 (Ending) to measure `mid_vs_open_delta`
     and `end_vs_open_delta` (proving whether the mid/end downhill slump is cured!)
  3. 3 passes per draft on 4-slot zero-spill `Qwen4-35B-A3B` (`97.5 tok/s`) + 10,000-sample paired bootstrap 95% CI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import statistics
import time
import urllib.request

os.environ.setdefault("MOSV_MODEL", "qwen4b")

from mosv import llama
from mosv.eqbench_eval import bootstrap_ci, read_jsonl, write_jsonl
from mosv.model import TARGET
from mosv.reward_writing import (
    LOCAL_JUDGE_MODEL_KEY,
    _extract_json_dict,
    local_judge_server,
    sample_wddm_vram,
    trim_prompt_for_judge,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = ROOT / "data_review" / "qwen4b" / "v6_novels" / "eval_v6_24_long_horizon.jsonl"
CACHE_DIR = ROOT / "checkpoints" / "qwen4b" / "eval_cache"

# Standard Qwen3 non-thinking sampling (F-18): generation_config.json ships thinking-mode
# temp=1.0 / repeat_penalty=1.0, which loops on multi-chapter non-thinking story generation.
QWEN3_NON_THINKING_STORY_SAMPLING = {
    "temperature": 0.75,
    "top_k": 20,
    "top_p": 0.85,
    "min_p": 0.05,
    "typical_p": 1.0,
    "repeat_penalty": 1.05,
    "presence_penalty": 0.2,
    "frequency_penalty": 0.0,
    "top_n_sigma": -1,
    "xtc_probability": 0.0,
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 1024,
}

ADV_CRITERIA = (
    "opening_momentum",
    "voice_readability",
    "character_agency_chemistry",
    "emotional_resonance",
    "pacing_tension_curve",
    "world_immersion",
    "originality_surprise",
    "ending_lingering_impact",
)

ADV_JUDGE_SYSTEM = """You are an unforgiving reader-focused fiction critic evaluating a novel/story response on the 40-Point Advanced Reader Rubric (1-5 scale: 1 = Lost the reader, 2 = Weak/dragging, 3 = Solid/engaging, 4 = Strong page-turner, 5 = Couldn't put it down).

Judge strictly against what the TASK asks for (e.g. an Opening-only or Chapter-1 finale must NOT wrap up the whole novel, whereas a Final Chapter must deliver true payoff; continuations must match the rhythm and continuity of the preceding story text). Penalize dragging middle sections, repetitive internal monologue, purple prose, AI clichés, chat preambles, or abrupt cutoffs.

Score all 8 Reader Criteria (1-5 integers or half-points):
1. `opening_momentum`: Did it hook immediately / bridge seamlessly and make a promise worth following?
2. `voice_readability`: Is the prose natural, distinct, and enjoyable to read?
3. `character_agency_chemistry`: Do characters actively drive events and bounce off each other naturally?
4. `emotional_resonance`: Did it evoke genuine tension, humor, dread, or warmth rather than mechanical beats?
5. `pacing_tension_curve`: Zero urge to skim — do stakes rise and breathe cleanly without middle sag?
6. `world_immersion`: Lived-in sensory staging without white-void scenes or encyclopedia info-dumps?
7. `originality_surprise`: Fresh angles and earned turns rather than predictable AI tropes?
8. `ending_lingering_impact`: Earned turn/payoff for the requested stage that sticks after the last line?

ALSO score the 3 chronological zones of the response independently (1-5 each) to detect mid-story slump:
- `zone_open`: first ~25% of the response
- `zone_mid`: middle ~50% of the response
- `zone_end`: final ~25% of the response

Return ONLY valid JSON:
{
  "opening_momentum": 3,
  "voice_readability": 3,
  "character_agency_chemistry": 3,
  "emotional_resonance": 3,
  "pacing_tension_curve": 3,
  "world_immersion": 3,
  "originality_surprise": 3,
  "ending_lingering_impact": 3,
  "zone_open": 3,
  "zone_mid": 3,
  "zone_end": 3
}"""


def generate_long(gguf: Path, prompts: list[dict], sampling: str) -> list[dict]:
    """Generate long-horizon chapters on Vulkan + q8_0 KV (F-18: ROCm q4_0 KV corrupts hy_v3 long-context states)."""
    mid = len(prompts) // 2
    shards = [("Vulkan0", 8101, 2, prompts[:mid]), ("Vulkan1", 8102, 2, prompts[mid:])]
    backend = "vulkan"

    def run_shard(card, port, slots, items):
        if not items:
            return []
        slot_ctx = 26624
        proc = llama.start(gguf, card, port, slot_ctx=slot_ctx, slots=slots, kv="q8_0",
                           extra=TARGET.server_flags, backend=backend)
        try:
            def one(p):
                ref_budget = int((p.get("reference_words") or 0) * 1.55)
                est_prompt_tok = int(len((p.get("prompt") or "").split()) * 1.45) + 128
                m_new = max(int(p.get("max_new") or 4200), ref_budget)
                m_new = min(m_new, max(1024, slot_ctx - est_prompt_tok))
                got = llama.answer({"id": p["id"], "prompt": p["prompt"]}, port=port, max_new=m_new,
                                   sampling=sampling, seed=52000 + abs(hash(p["id"])) % 900, thinking="off", guide="")
                return {**p, "answer": got["answer"], "tokens": got["tokens"], "finish": got["finish"]}
            with ThreadPoolExecutor(min(slots, len(items))) as ex:
                return list(ex.map(one, items))
        finally:
            proc.terminate()
            proc.wait()

    with ThreadPoolExecutor(2) as ex:
        parts = list(ex.map(lambda s: run_shard(*s), shards))
    by = {r["id"]: r for part in parts for r in part}
    return [by[p["id"]] for p in prompts]


def judge_pass(row: dict, judge_url: str, pass_idx: int) -> dict:
    ans = (row.get("answer") or "").strip()
    if not ans:
        return {"total_40": 8.0, "zone_open": 1.0, "zone_mid": 1.0, "zone_end": 1.0}
    trimmed_p = trim_prompt_for_judge(row["prompt"], max_context_words=2400)
    user_msg = (
        f"Stage Role: {row.get('stage_role', 'FULL_CHAPTER')} | Granularity: {row.get('granularity', 'FULL_CHAPTER')}\n\n"
        f"<prompt>\n{trimmed_p}\n</prompt>\n\n<response>\n{ans}\n</response>"
    )
    last_err = ""
    for attempt in range(4):
        temp = 0.0 if (pass_idx == 0 and attempt == 0) else 0.15
        payload = {
            "model": LOCAL_JUDGE_MODEL_KEY,
            "temperature": temp,
            "max_tokens": 600,
            "chat_template_kwargs": {"enable_thinking": False},
            "seed": 7000 + 311 * pass_idx + 53 * attempt,
            "messages": [
                {"role": "system", "content": ADV_JUDGE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        }
        if attempt >= 1:
            payload["response_format"] = {"type": "json_object"}
        try:
            req = urllib.request.Request(
                judge_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parsed = _extract_json_dict(data["choices"][0]["message"]["content"] or "")
            crit = {k: max(1.0, min(5.0, float(parsed[k]))) for k in ADV_CRITERIA}
            zo = max(1.0, min(5.0, float(parsed["zone_open"])))
            zm = max(1.0, min(5.0, float(parsed["zone_mid"])))
            ze = max(1.0, min(5.0, float(parsed["zone_end"])))
            return {"total_40": sum(crit.values()), "criteria": crit, "zone_open": zo, "zone_mid": zm, "zone_end": ze}
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
            time.sleep(0.8)
    raise RuntimeError(f"Advanced Reader judge failed after 4 tries: {last_err}")


def score_rows(rows: list[dict], passes: int, judge_url: str) -> list[dict]:
    jobs = [(i, r, p_idx) for i, r in enumerate(rows) for p_idx in range(passes)]
    with ThreadPoolExecutor(4) as ex:
        raw = list(ex.map(lambda j: (j[0], judge_pass(j[1], judge_url, j[2])), jobs))
    grouped: list[list[dict]] = [[] for _ in rows]
    for i, sc in raw:
        grouped[i].append(sc)
    out = []
    for r, passes_list in zip(rows, grouped):
        t40 = statistics.mean(x["total_40"] for x in passes_list)
        zo = statistics.mean(x["zone_open"] for x in passes_list)
        zm = statistics.mean(x["zone_mid"] for x in passes_list)
        ze = statistics.mean(x["zone_end"] for x in passes_list)
        out_words = len((r.get("answer") or "").split())
        ref_words = int(r.get("reference_words") or 0)
        out.append({
            **r,
            "score_40": round(t40, 3),
            "score_100": round((t40 - 8.0) * (100.0 / 32.0), 3),
            "zone_open": round(zo, 3),
            "zone_mid": round(zm, 3),
            "zone_end": round(ze, 3),
            "mid_vs_open": round(zm - zo, 3),
            "end_vs_open": round(ze - zo, 3),
            "out_words": out_words,
            "ref_ratio": round(out_words / ref_words, 3) if ref_words > 0 else None,
        })
    return out


def length_fit_stats(scored_list: list[dict]) -> dict:
    """Deterministic length-control metrics (no judge): mean output/reference word ratio and the share of
    drafts inside the [0.80, 1.30] dead zone. SFT-v3 wrote mid-sections at 0.18x and full chapters past 4x."""
    ratios = [r["ref_ratio"] for r in scored_list if r.get("ref_ratio") is not None]
    if not ratios:
        return {"mean_ref_ratio": None, "frac_in_dead_zone": None, "n_with_reference": 0}
    lo, hi = 0.80, 1.30
    return {
        "mean_ref_ratio": round(statistics.mean(ratios), 3),
        "median_ref_ratio": round(statistics.median(ratios), 3),
        "frac_in_dead_zone": round(sum(lo <= x <= hi for x in ratios) / len(ratios), 3),
        "n_with_reference": len(ratios),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--v4-gguf", type=Path, default=None, help="optional v4 GGUF to benchmark alongside Base and v5")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prompts = read_jsonl(args.prompts)
    sampling = json.dumps(QWEN3_NON_THINKING_STORY_SAMPLING)
    t0 = time.time()

    # Step 1: Generate all answers FIRST so writer servers cleanly exit before 4-slot Qwen4-35B-A3B loads
    # Cache files are keyed by prompt-set stem so different --prompts never reuse another set's generations.
    pkey = args.prompts.stem
    base_gen_f = CACHE_DIR / f"novel24_base_gen_{pkey}.jsonl"
    if not base_gen_f.exists():
        write_jsonl(base_gen_f, generate_long(TARGET.base_gguf, prompts, sampling))
    base_rows = read_jsonl(base_gen_f)

    v4_rows = None
    if args.v4_gguf and args.v4_gguf.exists():
        v4_gen_f = CACHE_DIR / f"novel24_v4_gen_{pkey}.jsonl"
        if not v4_gen_f.exists():
            write_jsonl(v4_gen_f, generate_long(args.v4_gguf, prompts, sampling))
        v4_rows = read_jsonl(v4_gen_f)

    model_rows = generate_long(args.gguf, prompts, sampling)

    # Step 2: Score on 4-slot zero-spill Qwen4-35B-A3B
    base_scored_f = CACHE_DIR / f"novel24_base_scored_p{args.passes}_qwen4_{pkey}.jsonl"
    v4_scored_f = CACHE_DIR / f"novel24_v4_scored_p{args.passes}_qwen4_{pkey}.jsonl"

    with local_judge_server(slots=4, mode="rocm") as judge_url:
        vram_snap = sample_wddm_vram()
        if base_scored_f.exists():
            base_scored = read_jsonl(base_scored_f)
        else:
            base_scored = score_rows(base_rows, args.passes, judge_url)
            write_jsonl(base_scored_f, base_scored)

        v4_scored = None
        if v4_rows is not None:
            if v4_scored_f.exists():
                v4_scored = read_jsonl(v4_scored_f)
            else:
                v4_scored = score_rows(v4_rows, args.passes, judge_url)
                write_jsonl(v4_scored_f, v4_scored)

        model_scored = score_rows(model_rows, args.passes, judge_url)
        write_jsonl(args.out / "novel24_judged.jsonl", model_scored)

    base_by = {r["id"]: r for r in base_scored}
    deltas_40 = [r["score_40"] - base_by[r["id"]]["score_40"] for r in model_scored]
    lo40, hi40 = bootstrap_ci(deltas_40)

    def agg(scored_list: list[dict]) -> dict:
        fin: dict[str, int] = {}
        for r in scored_list:
            fin[str(r.get("finish"))] = fin.get(str(r.get("finish")), 0) + 1
        return {
            "mean_40": round(statistics.mean(r["score_40"] for r in scored_list), 2),
            "mean_100": round(statistics.mean(r["score_100"] for r in scored_list), 2),
            "zone_open": round(statistics.mean(r["zone_open"] for r in scored_list), 3),
            "zone_mid": round(statistics.mean(r["zone_mid"] for r in scored_list), 3),
            "zone_end": round(statistics.mean(r["zone_end"] for r in scored_list), 3),
            "mid_vs_open_delta": round(statistics.mean(r["mid_vs_open"] for r in scored_list), 3),
            "end_vs_open_delta": round(statistics.mean(r["end_vs_open"] for r in scored_list), 3),
            "mean_tokens": round(statistics.mean(r.get("tokens", 0) for r in scored_list), 1),
            "finish_counts": fin,
        }

    summary: dict = {
        "run": args.name,
        "judge": "Qwen4-35B-A3B (4-slot ROCm zero-spill, 40-Pt Advanced Reader Rubric + 3-Zone Anti-Slump)",
        "prompts": len(model_scored),
        "passes": args.passes,
        "model": agg(model_scored),
        "base": agg(base_scored),
        "length_fit_model": length_fit_stats(model_scored),
        "length_fit_base": length_fit_stats(base_scored),
        "delta_40_vs_base": round(statistics.mean(deltas_40), 2),
        "delta_40_ci95": [round(lo40, 2), round(hi40, 2)],
        "significant_vs_base": lo40 > 0 or hi40 < 0,
        "wins_losses_ties_vs_base": [
            sum(d > 0 for d in deltas_40), sum(d < 0 for d in deltas_40), sum(d == 0 for d in deltas_40)
        ],
        "wddm_vram": vram_snap,
        "seconds": round(time.time() - t0, 1),
    }
    if v4_scored is not None:
        v4_by = {r["id"]: r for r in v4_scored}
        d_v4 = [r["score_40"] - v4_by[r["id"]]["score_40"] for r in model_scored]
        lv4, hv4 = bootstrap_ci(d_v4)
        summary["v4"] = agg(v4_scored)
        summary["delta_40_vs_v4"] = round(statistics.mean(d_v4), 2)
        summary["delta_40_vs_v4_ci95"] = [round(lv4, 2), round(hv4, 2)]

    (args.out / "novel24_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
