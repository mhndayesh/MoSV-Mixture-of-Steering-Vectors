"""Fast SFT-v4 vs Cached Base & SFT-v3 Comparison (reuses cached Base/v2/v3 outputs!).

Generates ONLY SFT-v4 answers via Vulkan llama-server (q8_0 KV, DRY=0.8, non-thinking)
on the exact 4 guard prompts + 8 story prompts from `sft_v3_vs_v2_vs_base_comparison.json`,
and compares habit penalty, repetition, stop rate, length fit, and guard accuracy side-by-side.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("MOSV_MODEL", "qwen4b")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mosv.config import CONFIG
from mosv.eval_novel_v5 import QWEN3_NON_THINKING_STORY_SAMPLING, length_fit_stats
from mosv.reward_writing import paragraph_repetition_penalty, v6_habit_penalty

CACHED_JSON = ROOT / "results" / "samples" / "sft_v3_vs_v2_vs_base_comparison.json"
V6_EVAL = ROOT / "data_review" / "qwen4b" / "v6_novels" / "eval_v6_24_long_horizon.jsonl"
V7_EVAL = ROOT / "data_review" / "qwen4b" / "v7_novels_round2" / "eval_v6_v7_long_horizon.jsonl"
GGUF_PATH = ROOT / "checkpoints" / "qwen4b" / "sft_v4_self_settled_6x256" / "MoSV-Story-Writer-SFT-v4-Q8_0.gguf"
OUT_JSON = ROOT / "results" / "samples" / "sft_v4_vs_cached_comparison.json"

LLAMA_SERVER = CONFIG.get("tools", {}).get("llama_server", "C:/llm/tq-vulkan/build/bin/llama-server.exe")
PORT = 8194


def wait_health(port: int, timeout: float = 90.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server on port {port} failed to become healthy")


def chat_complete(port: int, prompt: str, max_tokens: int) -> tuple[str, str]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        **QWEN3_NON_THINKING_STORY_SAMPLING,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.loads(r.read().decode("utf-8"))
    choice = res["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason", "unknown")


def main() -> None:
    cached = json.loads(CACHED_JSON.read_text(encoding="utf-8"))

    # Index prompts by ID across v6 and v7 eval files
    prompt_by_id = {}
    for pfile in (V6_EVAL, V7_EVAL):
        if pfile.exists():
            with open(pfile, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        prompt_by_id[obj["id"]] = obj

    cmd = [
        LLAMA_SERVER,
        "-m", str(GGUF_PATH),
        "--port", str(PORT),
        "-c", "26624",
        "-ngl", "999",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--device", "Vulkan0",
    ]
    print(f"[eval-v4] starting Vulkan llama-server on {GGUF_PATH.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_health(PORT)
        print("[eval-v4] server healthy! Running 4 guards + 8 stories (reusing cached Base/v2/v3)...", flush=True)

        guard_rows = []
        for g in cached["guards"]:
            txt, fin = chat_complete(PORT, g["prompt"], 512)
            expect = g.get("expect_substr", [])
            ok = all(sub.lower() in txt.lower() for sub in expect) if expect else (len(txt.strip()) > 20)
            guard_rows.append({
                "id": g["id"],
                "title": g["title"],
                "sft_v4": txt,
                "v4_finish": fin,
                "v4_pass": ok,
                "v3_pass": g.get("v3_pass"),
            })
            print(f"  [guard] {g['id']}: pass={ok} (words={len(txt.split())})", flush=True)

        story_rows = []
        for s in cached["stories"]:
            sid = s["id"]
            pobj = prompt_by_id.get(sid)
            if not pobj:
                raise KeyError(f"Prompt ID {sid} not found in eval files")
            ref_words = int(s["ref_words"])
            max_new = max(768, min(18000, int(ref_words * 1.8)))
            t0 = time.time()
            v4_ans, v4_fin = chat_complete(PORT, pobj["prompt"], max_new)
            dt = time.time() - t0
            v4_words = len(v4_ans.split())
            v4_hab, _, v4_hlist = v6_habit_penalty(v4_ans)
            v4_rep, _ = paragraph_repetition_penalty(v4_ans)
            story_rows.append({
                "id": sid,
                "granularity": s["granularity"],
                "source_book": s["source_book"],
                "ref_words": ref_words,
                "base_words": s["base_words"],
                "v3_words": s["v3_words"],
                "v4_words": v4_words,
                "base_finish": s["base_finish"],
                "v3_finish": s["v3_finish"],
                "v4_finish": v4_fin,
                "ref_habit_pen": s["ref_habit_pen"],
                "base_habit_pen": s["base_habit_pen"],
                "v3_habit_pen": s["v3_habit_pen"],
                "v4_habit_pen": round(v4_hab, 3),
                "v4_habits": v4_hlist,
                "v4_rep_pen": round(v4_rep, 3),
                "v4_seconds": round(dt, 1),
                "v4_ans": v4_ans,
            })
            print(
                f"  [story] {sid[:28]:<28} | ref={ref_words:4d}w | base={s['base_words']:4d}w v3={s['v3_words']:4d}w v4={v4_words:4d}w "
                f"| hab: base={s['base_habit_pen']:.2f} v3={s['v3_habit_pen']:.2f} v4={v4_hab:.2f} | fin={v4_fin} ({dt:.1f}s)",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    v4_fit = length_fit_stats([{"out_words": r["v4_words"], "ref_words": r["ref_words"]} for r in story_rows])
    v3_fit = length_fit_stats([{"out_words": r["v3_words"], "ref_words": r["ref_words"]} for r in story_rows])
    base_fit = length_fit_stats([{"out_words": r["base_words"], "ref_words": r["ref_words"]} for r in story_rows])

    summary = {
        "gguf": str(GGUF_PATH),
        "guards_passed": f"{sum(g['v4_pass'] for g in guard_rows)}/{len(guard_rows)}",
        "clean_stops": {
            "base": f"{sum(r['base_finish'] == 'stop' for r in story_rows)}/8",
            "sft_v3": f"{sum(r['v3_finish'] == 'stop' for r in story_rows)}/8",
            "sft_v4": f"{sum(r['v4_finish'] == 'stop' for r in story_rows)}/8",
        },
        "mean_habit_penalty": {
            "real_book": round(statistics.mean(r["ref_habit_pen"] for r in story_rows), 3),
            "base": round(statistics.mean(r["base_habit_pen"] for r in story_rows), 3),
            "sft_v3": round(statistics.mean(r["v3_habit_pen"] for r in story_rows), 3),
            "sft_v4": round(statistics.mean(r["v4_habit_pen"] for r in story_rows), 3),
        },
        "v4_loops": sum(r["v4_rep_pen"] >= 1.5 for r in story_rows),
        "length_fit": {"base": base_fit, "sft_v3": v3_fit, "sft_v4": v4_fit},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "guards": guard_rows, "stories": story_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 80)
    print("SFT-v4 vs CACHED BASE & SFT-v3 SUMMARY")
    print("=" * 80)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
