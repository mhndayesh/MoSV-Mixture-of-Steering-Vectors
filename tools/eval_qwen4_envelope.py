"""Systematic 0% -> 8% MoSV Steering Envelope sweep & multi-chapter eval on Qwen4-35B-A3B NVFP4.

Measures at each exact flat per-layer runtime ratio (0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
  1. Held-out book-disjoint long-form eval NLL & PPL (`eval_longform_v1.jsonl`)
  2. True runtime per-layer ||Expert(x)|| / ||Base MoE(x)|| mean, p95, max, cosine
  3. Real multi-turn chapter generation (Stone Age hunter in modern city + crime mystery + sci-fi)
     scored on working memory, AI-slop count, dialogue density, and 4-gram repetition/copy loops.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from mosv.experts_qwen3 import Steer
from mosv.qwen4 import load_qwen4
from mosv.sft_qwen4 import CrossEntropy, _apply_chat, forward_hidden, shifted_from_token_labels, speed_flags, token_cache

SLOP_WORDS = (
    "kaelen", "elara", "voss", "lyra", "aethra", "luminari", "whispered secrets",
    "echoes of", "tapestry of", "humming black stone", "song of bridges", "keepers of balance",
)

PROMPTS = [
    {
        "id": "stone_age_modern",
        "turns": [
            (
                "Write Chapter 1 (about 400 words) of a grounded sci-fi story: Tomas, a 15-year-old hunter from a "
                "Stone Age forest village carrying a bone knife and a cracked clay flask, falls through a sinkhole "
                "into a modern 2026 city street at night with asphalt, neon signs, cars, and smartphones. "
                "Keep it concrete and sensory—no magic, no glowing crystals, no fantasy."
            ),
            (
                "Write Chapter 2 (about 400 words). Tomas hides in a 24-hour convenience store and meets Maya, "
                "the tired night-shift clerk. Show concrete dialogue and physical details—make sure his bone knife "
                "and cracked clay flask are still consistent."
            ),
        ],
        "must_remember": ["tomas", "bone knife", "flask", "maya"],
        "must_ground": ["asphalt", "car", "phone", "neon", "store", "fluorescent", "plastic", "glass", "door", "register"],
    },
    {
        "id": "harbor_mystery",
        "turns": [
            (
                "Write Chapter 1 (about 400 words) of a grounded detective story: Inspector Halim investigates "
                "a drowned shipbroker found at Pier 4 with a brass compass stopped at 2:15 and a wet train ticket "
                "to Marseille in his coat pocket. Include sharp dialogue with the harbor watchman."
            ),
            (
                "Write Chapter 2 (about 400 words). Halim interviews the dead man's bookkeeper, Claire, at her "
                "office. Keep the Pier 4, brass compass, 2:15, and Marseille ticket clues consistent."
            ),
        ],
        "must_remember": ["halim", "pier 4", "compass", "marseille", "claire"],
        "must_ground": ["coat", "desk", "rain", "ledger", "dock", "coffee", "paper", "chair", "window"],
    },
]


def ngram_rep(text: str, n: int = 4) -> float:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < n + 5:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / max(len(grams), 1)


def score_story(turns_out: list[str], spec: dict) -> dict:
    full = "\n".join(turns_out)
    low = full.lower()
    mem_hits = sum(1 for k in spec["must_remember"] if k in low)
    mem_total = len(spec["must_remember"])
    slop = sum(low.count(s) for s in SLOP_WORDS)
    ground = sum(1 for g in spec["must_ground"] if g in low)
    dlg_turns = sum(1 for t in turns_out if '"' in t or "\u201c" in t)
    max_r4 = max((ngram_rep(t, 4) for t in turns_out), default=0.0)
    words = [len(t.split()) for t in turns_out]
    # 0-100 composite matching Qwen3-4B rubric structure
    score = (
        40.0 * (mem_hits / max(mem_total, 1))
        + 20.0 * min(1.0, ground / 4.0)
        + 15.0 * (dlg_turns / max(len(turns_out), 1))
        + 15.0 * max(0.0, 1.0 - slop / 3.0)
        + 10.0 * max(0.0, 1.0 - max_r4 / 0.15)
    )
    return {
        "score": round(score, 1),
        "mem": f"{mem_hits}/{mem_total}",
        "slop": slop,
        "ground": ground,
        "dlg": f"{dlg_turns}/{len(turns_out)}",
        "max_r4": round(max_r4, 4),
        "words": words,
    }


@torch.no_grad()
def generate_chat(
    model, tok, messages: list[dict], max_new_tokens: int = 520,
    temp: float = 1.0, top_p: float = 0.95, top_k: int = 20, rep_pen: float = 1.0,
) -> str:
    ids = _apply_chat(tok, messages, add_gen=True)
    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
    eos = [248046, 248044] if getattr(tok, "eos_token_id", None) in (248044, 248046) else tok.eos_token_id
    out = model.generate(
        input_ids=inp,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        do_sample=True,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=rep_pen,
        pad_token_id=248044 if isinstance(eos, list) else tok.eos_token_id,
        eos_token_id=eos,
    )
    gen_ids = out[0, len(ids) :].tolist()
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Envelope sweep (0% -> 8%) for Qwen4-35B-A3B MoSV")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--ckpt", required=True, help="steer_sft_final.pt or steer_sft_best.pt")
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratios", default="0.0,0.02,0.03,0.04,0.05,0.06,0.08")
    ap.add_argument("--temp", type=float, default=1.0, help="Qwen4 native temperature=1.0")
    ap.add_argument("--top-p", type=float, default=0.95, help="Qwen4 native top_p=0.95")
    ap.add_argument("--top-k", type=int, default=20, help="Qwen4 native top_k=20")
    ap.add_argument("--rep-pen", type=float, default=1.0, help="Qwen4 native repetition_penalty=1.0")
    ap.add_argument("--eval-max-examples", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--ple-device", default="cuda")
    ap.add_argument("--no-gen", action="store_true")
    args = ap.parse_args()

    speed_flags()
    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = ck.get("steer", ck)
    layers = tuple(int(x) for x in st["layers"])
    ff = int(st["ff"])
    classes = list(st["classes"])

    model, tok = load_qwen4(args.model, device="cuda", ple_device=args.ple_device)
    width = int(model.config.hidden_size)
    steer = Steer(classes=classes, width=width, device="cuda", ff=ff, layers=layers, force_expert=1, max_mlp_ratio=0.0)
    steer.load(st)
    steer.attach(model)

    # Save pristine trained down weights so each ratio scales cleanly from the exact same baseline
    orig_down = {l: steer.experts[l]["down"].detach().clone() for l in layers}

    cache_dir = Path(args.out).parent / "_eval_cache"
    eval_ds = token_cache([args.eval_data], args.model, tok, cache_dir, "eval_sweep", args.max_tokens, args.eval_max_examples, 42)

    # Build calibration inputs (first 4 eval sequences, capped at 1024 tokens for fast exact measurement)
    calib_inputs = [eval_ds.get_item(i)[0][:1024].unsqueeze(0).to("cuda") for i in range(min(4, len(eval_ds)))]

    # Measure raw trained envelope
    raw_env = steer.measure_envelope(model, calib_inputs, expert_idx=1)
    print("[sweep] Raw trained envelope:", json.dumps(raw_env), flush=True)

    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    results = {"model": args.model, "ckpt": args.ckpt, "layers": list(layers), "ff": ff, "raw_envelope": raw_env, "sweep": []}

    for r in ratios:
        with torch.no_grad():
            for l in layers:
                steer.experts[l]["down"].copy_(orig_down[l])
        if r <= 0.0:
            steer.dial = 0.0
            cal_info = {"scales": {int(l): 0.0 for l in layers}, "after": {}}
        else:
            steer.dial = 1.0
            cal_info = steer.calibrate_envelope(model, calib_inputs, target_ratio=r, max_p95_ratio=r * 2.5, expert_idx=1, inplace=True)

        # 1. Held-out eval NLL / PPL
        tl, tn = 0.0, 0
        with torch.no_grad():
            for i in range(len(eval_ds)):
                ids_cpu, lbl_cpu, _, _ = eval_ds.get_item(i)
                ids = ids_cpu.to("cuda")
                lab = shifted_from_token_labels(lbl_cpu.to("cuda"))
                h = forward_hidden(model, ids)
                l_val, n_val = CrossEntropy.evaluate(h, model.lm_head.weight, lab)
                tl, tn = tl + l_val, tn + n_val
        ev_loss = tl / max(tn, 1)
        ev_ppl = math.exp(min(ev_loss, 20.0))

        # 2. Multi-chapter generation rubric
        gen_scores = []
        gen_samples = {}
        if not args.no_gen:
            torch.manual_seed(42)
            for spec in PROMPTS:
                msgs = []
                outs = []
                for turn in spec["turns"]:
                    msgs.append({"role": "user", "content": turn})
                    ans = generate_chat(model, tok, msgs, temp=args.temp, top_p=args.top_p, top_k=args.top_k, rep_pen=args.rep_pen)
                    msgs.append({"role": "assistant", "content": ans})
                    outs.append(ans)
                sc = score_story(outs, spec)
                gen_scores.append(sc)
                gen_samples[spec["id"]] = {"score": sc, "turns": outs}

        mean_gen = round(sum(s["score"] for s in gen_scores) / max(len(gen_scores), 1), 1) if gen_scores else None
        row = {
            "target_ratio": r,
            "eval_loss": round(ev_loss, 4),
            "eval_ppl": round(ev_ppl, 2),
            "gen_mean_score": mean_gen,
            "gen_details": gen_scores,
            "scales": cal_info["scales"],
            "measured_after": cal_info["after"],
            "samples": gen_samples,
        }
        results["sweep"].append(row)
        print(
            f"[sweep] ratio={r*100:4.1f}% | eval_loss={ev_loss:.4f} (ppl={ev_ppl:.2f}) | gen={mean_gen} | details={gen_scores}",
            flush=True,
        )

    results["seconds"] = round(time.time() - t0, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[sweep] DONE in {results['seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
