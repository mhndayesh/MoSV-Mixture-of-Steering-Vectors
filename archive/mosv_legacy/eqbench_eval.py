"""Robust EQ-Bench Creative Writing v3 evaluation (fixes the 2026-12-08 judge-noise bugs).

What was wrong before (eval_eqbench_qwen.py):
  * judge max_tokens=900 cut off ~17% of judge replies before the scores -> missing criteria were silently dropped,
    and a reply with zero parsed criteria scored the story 0.0 (one story swung 48 points between calls).
  * the base stories were re-judged in every run (one call each), so "delta vs base" carried two judges' noise.
  * one judge call per story; DeepSeek is not deterministic even at temperature 0 (~10 pt per-story spread).

What this does:
  * max_tokens=3000, all 22 criteria must parse (else retry, up to 4 tries), last match wins.
  * every story is judged `passes` times and averaged.
  * base scores are judged ONCE per (story, seed) and cached; every run compares against the same cached numbers.
  * optional several generation seeds per prompt (for model AND base), so sampling luck averages out too.
  * paired per-prompt deltas with a bootstrap 95% CI. If the CI crosses 0, the run did not beat base.

Usage:
  python -m mosv.eqbench_eval --name RUN --out DIR --gguf MODEL.gguf [--passes 3] [--seeds 2]
  python -m mosv.eqbench_eval --name RUN --out DIR --answers existing_mosv.jsonl   # re-score, no generation
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(r"C:\projects\ll steering  playground\creative data\benchmarks\eq_creative_writing_v3")
CACHE_DIR = ROOT / "checkpoints" / "qwen4b" / "eval_cache"
BASE_SEED0 = CACHE_DIR / "base_seed0.jsonl"
LOWER_IS_BETTER = {
    "Meandering", "Weak Dialogue", "Tell-Don't-Show", "Unsurprising or Uncreative", "Amateurish",
    "Purple Prose", "Overwrought", "Incongruent Ending Positivity", "Unearned Transformations",
}
MAX_NEW = 4096


def bench():
    raw = json.loads((BENCH_DIR / "creative_writing_prompts_v3.json").read_text(encoding="utf-8"))
    prompts = [{"id": str(k), **v} for k, v in raw.items()]
    criteria = [l.strip() for l in (BENCH_DIR / "creative_writing_criteria.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    tpl = (BENCH_DIR / "creative_writing_judging_prompt.txt").read_text(encoding="utf-8")
    return prompts, criteria, tpl


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def parse_scores(text: str, criteria: list[str]) -> dict[str, float]:
    out = {}
    for c in criteria:
        hits = re.findall(rf"{re.escape(c)}\s*\**\s*[:\-]\s*\**\s*(\d+(?:\.\d+)?)", text, re.I)
        if hits:
            out[c] = max(0.0, min(20.0, float(hits[-1])))
    return out


def story_score(sc: dict[str, float], criteria: list[str]) -> float:
    vals = [(20.0 - sc[c]) if c in LOWER_IS_BETTER else sc[c] for c in criteria]
    return sum(vals) / len(vals) * 5.0


def judge_once(prompt: str, answer: str, criteria, tpl, key: str, pass_idx: int = 0) -> float:
    if not (answer or "").strip():
        return 0.0
    from mosv.reward_writing import deepseek_url_and_model

    url, resolved_model = deepseek_url_and_model(key, "deepseek-chat")
    is_local = key.startswith(("http://", "https://"))
    is_lmstudio_proxy = is_local and ":1234/" in url
    msg = tpl.format(writing_prompt=prompt, test_model_response=answer, creative_writing_criteria="\n".join(criteria),
                     lower_is_better_criteria="\n".join(sorted(LOWER_IS_BETTER)))
    last = None
    for attempt in range(4):
        temp = (0.0 if (pass_idx == 0 and attempt == 0) else 0.15) if is_local else 0.0
        messages = (
            [{"role": "system", "content": "Reasoning effort is set to off."}, {"role": "user", "content": msg}]
            if is_lmstudio_proxy else [{"role": "user", "content": msg}]
        )
        payload: dict = {"model": resolved_model, "temperature": temp, "max_tokens": 3000, "messages": messages}
        if is_local and not is_lmstudio_proxy:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if is_local:
            payload["seed"] = 1000 * pass_idx + 37 * attempt
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if not is_local:
            headers["Authorization"] = f"Bearer {key}"
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            data = json.loads(urllib.request.urlopen(req, timeout=240).read().decode("utf-8"))
            sc = parse_scores(data["choices"][0]["message"]["content"], criteria)
            if len(sc) == len(criteria):
                return story_score(sc, criteria)
            last = f"parsed {len(sc)}/{len(criteria)}"
        except Exception as e:  # noqa: BLE001 - network / rate limit: retry
            last = repr(e)
        time.sleep(1 if is_local else (2 + 3 * attempt))
    raise RuntimeError(f"judge failed after 4 tries: {last}")


def judge_rows(rows: list[dict], passes: int, criteria, tpl, key: str) -> list[list[float]]:
    is_local = key.startswith(("http://", "https://"))
    workers = (1 if ":1234/" in key else 4) if is_local else 16
    jobs = [(i, r, p_idx) for i, r in enumerate(rows) for p_idx in range(passes)]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda j: (j[0], judge_once(j[1]["prompt"], j[1]["answer"], criteria, tpl, key, j[2])), jobs))
    out = [[] for _ in rows]
    for i, s in res:
        out[i].append(round(s, 3))
    return out


def generate(gguf: Path, prompts: list[dict], seed_index: int, sampling: str, extra) -> list[dict]:
    from mosv import llama

    use_rocm = llama.ROCM_SERVER.exists()
    shards = (
        [("ROCm0", 8101, 11, prompts[:22]), ("ROCm1", 8102, 5, prompts[22:])]
        if use_rocm else
        [("Vulkan0", 8101, 4, prompts[:10]), ("Vulkan1", 8102, 11, prompts[10:])]
    )
    backend = "rocm" if use_rocm else "vulkan"

    def shard(card, port, slots, items):
        proc = llama.start(gguf, card, port, slot_ctx=MAX_NEW + 512, slots=slots, kv="q8_0", extra=extra, backend=backend)
        try:
            def one(p):
                got = llama.answer({"id": p["id"], "prompt": p["writing_prompt"]}, port=port, max_new=MAX_NEW,
                                   sampling=sampling, seed=42000 + int(p["id"]) + 1000 * seed_index, thinking="off", guide="")
                return {"id": p["id"], "seed": seed_index, "prompt": p["writing_prompt"], "answer": got["answer"],
                        "tokens": got["tokens"], "finish": got["finish"]}
            with ThreadPoolExecutor(slots) as ex:
                return list(ex.map(one, items))
        finally:
            proc.terminate()
            proc.wait()

    with ThreadPoolExecutor(2) as ex:
        parts = list(ex.map(lambda s: shard(*s), shards))
    by = {r["id"]: r for part in parts for r in part}
    return [by[p["id"]] for p in prompts]


def base_scores(prompts, seeds: int, passes: int, criteria, tpl, key: str, sampling, extra,
                cache_tag: str = "") -> dict[str, list[float]]:
    """Cached base (Qwen3-4B-Instruct-2507 Q8_0) per-prompt scores, pooled over `seeds` generations x `passes` judges."""
    from mosv.model import TARGET

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{cache_tag}" if cache_tag else ""
    pooled = {p["id"]: [] for p in prompts}
    for s in range(seeds):
        gen_f, score_f = CACHE_DIR / f"base_seed{s}.jsonl", CACHE_DIR / f"base_seed{s}_scores{suffix}.json"
        if not gen_f.exists():
            rows = generate(TARGET.base_gguf, prompts, s, sampling, extra)
            by = {r["id"]: r for r in rows}
            write_jsonl(gen_f, [{**by[p["id"]], "seed": s, "prompt": p["writing_prompt"]} for p in prompts])
        cache = json.loads(score_f.read_text(encoding="utf-8")) if score_f.exists() else {}
        rows = read_jsonl(gen_f)
        need_rows = [r for r in rows if len(cache.get(r["id"], [])) < passes]
        if need_rows:
            more = judge_rows(need_rows, passes, criteria, tpl, key)
            for r, sc in zip(need_rows, more):
                cache[r["id"]] = (cache.get(r["id"], []) + sc)[:passes]
            score_f.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        for p in prompts:
            pooled[p["id"]] += cache[p["id"]][:passes]
    return pooled


def bootstrap_ci(xs: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--answers", type=Path, help="re-score an existing mosv.jsonl instead of generating (1 seed)")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--judge", default="deepseek", help="deepseek | local (Qwen4-35B-A3B 2-GPU ROCm) | lmstudio | http://...")
    a = ap.parse_args()
    if not a.gguf and not a.answers:
        sys.exit("give --gguf or --answers")

    from contextlib import nullcontext
    from mosv.core import recommended_sampling
    from mosv.model import TARGET
    from mosv.reward_writing import LOCAL_JUDGE_GGUF, load_deepseek_key, local_judge_server, sample_wddm_vram

    prompts, criteria, tpl = bench()
    sampling = json.dumps(recommended_sampling(TARGET.hf))
    seeds = 1 if a.answers else a.seeds
    t0 = time.time()

    # Step 1: Generate all answers FIRST (and cache any missing base seeds) so writer servers exit before local judge starts
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for s in range(seeds):
        gen_f = CACHE_DIR / f"base_seed{s}.jsonl"
        if not gen_f.exists():
            rows = generate(TARGET.base_gguf, prompts, s, sampling, TARGET.server_flags)
            by = {r["id"]: r for r in rows}
            write_jsonl(gen_f, [{**by[p["id"]], "seed": s, "prompt": p["writing_prompt"]} for p in prompts])

    model_rows: list[dict] = []
    for s in range(seeds):
        if a.answers:
            by = {r["id"]: r for r in read_jsonl(a.answers)}
            rows = [{**by[p["id"]], "seed": 0, "prompt": p["writing_prompt"]} for p in prompts]
        else:
            rows = generate(a.gguf, prompts, s, sampling, TARGET.server_flags)
        model_rows += rows

    # Step 2: Score with zero GPU overlap when --judge local or --judge lmstudio
    use_local = a.judge in ("local", "lmstudio")
    ctx_mgr = (
        local_judge_server(slots=4, mode="lmstudio" if a.judge == "lmstudio" else "rocm")
        if use_local else nullcontext(a.judge if a.judge.startswith(("http://", "https://")) else load_deepseek_key())
    )
    cache_tag = "qwen4_35b_a3b" if use_local else ("custom_http" if a.judge.startswith(("http://", "https://")) else "")
    judge_desc = (f"{LOCAL_JUDGE_GGUF.name} (Qwen4-35B-A3B 2-GPU ROCm LM Studio config) max_tokens=3000, all 22 criteria required"
                  if use_local else "deepseek-chat t=0 max_tokens=3000, all 22 criteria required")
    with ctx_mgr as key:
        vram_snap = sample_wddm_vram() if use_local else {}
        model_scores = judge_rows(model_rows, a.passes, criteria, tpl, key)
        base = base_scores(prompts, seeds, a.passes, criteria, tpl, key, sampling, TARGET.server_flags, cache_tag=cache_tag)

    per_prompt = {p["id"]: [] for p in prompts}
    for r, sc in zip(model_rows, model_scores):
        r["scores"] = sc
        per_prompt[r["id"]] += sc
    write_jsonl(a.out / "judged.jsonl", model_rows)

    deltas = [statistics.mean(per_prompt[p["id"]]) - statistics.mean(base[p["id"]]) for p in prompts]
    lo, hi = bootstrap_ci(deltas)
    fin: dict[str, int] = {}
    for r in model_rows:
        fin[str(r.get("finish"))] = fin.get(str(r.get("finish")), 0) + 1
    summary = {
        "run": a.name, "judge": judge_desc,
        "passes": a.passes, "seeds": seeds, "prompts": len(prompts),
        "model_mean": round(statistics.mean(statistics.mean(per_prompt[p["id"]]) for p in prompts), 2),
        "base_mean_cached": round(statistics.mean(statistics.mean(base[p["id"]]) for p in prompts), 2),
        "delta": round(statistics.mean(deltas), 2), "delta_ci95": [round(lo, 2), round(hi, 2)],
        "significant": lo > 0 or hi < 0,
        "wins_losses_ties": [sum(d > 0 for d in deltas), sum(d < 0 for d in deltas), sum(d == 0 for d in deltas)],
        "finish_counts": fin,
        "mean_tokens": round(statistics.mean((r.get("tokens") or 0) for r in model_rows), 1),
        "wddm_vram": vram_snap,
        "seconds": round(time.time() - t0, 1),
    }
    (a.out / "summary_robust.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
