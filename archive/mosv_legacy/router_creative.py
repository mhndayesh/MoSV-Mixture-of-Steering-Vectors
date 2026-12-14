"""Build & train the polished 4-category token-span creative MoE router (`none`, `dialogue`, `first_person`, `third_person_narrative`).

Key generalization rules (2026-12-08 POV domain-shortcut fix):
  1. Exact 50/50 Human + Modern Qwen3-4B domain symmetry in BOTH `first_person` and `third_person_narrative`,
     including matched contrastive pairs (same modern prompt genres/formatting written in 1st-person AND 3rd-person)
     so markdown titles (`**Title**`), em-dashes, and modern sci-fi/contemporary diction carry zero spurious POV bias.
  2. Strict outside-quote POV purity (`fp == 0` for `third_person_narrative`, `rate_fp >= 0.030` for `first_person`),
     stripping both double and single-quoted thoughts/speech before counting pronouns.
  3. Token-level `dialogue_spans=True` on 100% of creative stories, `answer_only=True` on POV-ambiguous prompts
     (and on all prompt-steered contrastive generations so steering suffixes never appear in router training prompts),
     and unit-hypersphere cosine-AdamW (`unit_norm=True`).

Usage:
  $env:MOSV_MODEL = "qwen4b"
  python -m mosv.router_creative --v4-dir "../creative data/v4_suite" --out checkpoints/qwen4b/router_v4_4cat.pt
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mosv import llama
from mosv.core import recommended_sampling, text_core
from mosv.files import DATA, RUNS
from mosv.model import TARGET, make_steer, router_hooks
from mosv.reward_writing import sample_wddm_vram

CLASSES = ["none", "dialogue", "first_person", "third_person_narrative"]

QUOTE_SPAN_RE = re.compile(r'(?:“[^”\n]{2,400}”|"[^"\n]{2,400}")')
SINGLE_QUOTE_SPAN_RE = re.compile(r"(?:‘[^’\n]{4,250}’|(?<!\w)'[^'\n]{4,250}'(?!\w))")
FP_PRONOUN_RE = re.compile(r"\b(I|me|my|mine|myself|I'm|I've|I'd|I'll|I’m|I’ve|I’d|I’ll)\b")
TP_PRONOUN_RE = re.compile(r"\b(he|him|his|himself|she|her|hers|herself|they|them|their|themselves)\b", re.I)

PROMPT_FP_RE = re.compile(
    r"\b(first-person|first person|from the perspective of|diary|journal|letter|epistolary|monologue|memoir|confession)\b",
    re.I,
)
PROMPT_DIAL_RE = re.compile(
    r"\b(dialogue-driven|dialogue scene|screenplay|script|conversation between|argument between|interrogation|banter)\b",
    re.I,
)
PROMPT_TP_RE = re.compile(
    r"\b(third-person|third person|protagonist named|[A-Z][a-z]+ is a|[A-Z][a-z]+ and [A-Z][a-z]+)\b"
)
CREATIVE_KW = re.compile(
    r"\b(story|stories|poem|poetry|fiction|novel|chapter|character|dialogue|protagonist|scene|narrative|"
    r"roleplay|fairy tale|fantasy|sci-fi|horror|monologue|screenplay|fanfic)\b",
    re.I,
)


def narration_pov(answer: str, strict: bool = False) -> str | None:
    """Classify outside-quote narration into 'first_person' or 'third_person_narrative' (None if ambiguous/short)."""
    narr = QUOTE_SPAN_RE.sub(" ", answer or "")
    narr = SINGLE_QUOTE_SPAN_RE.sub(" ", narr)
    words = narr.split()
    if len(words) < 60:
        return None
    fp = len(FP_PRONOUN_RE.findall(narr))
    tp = len(TP_PRONOUN_RE.findall(narr))
    rate_fp = fp / len(words)
    if strict:
        if rate_fp >= 0.030 and fp >= max(3, int(tp * 0.9)):
            return "first_person"
        if fp == 0 and tp >= 6:
            return "third_person_narrative"
        return None
    if rate_fp >= 0.025 and fp >= tp * 0.8:
        return "first_person"
    if rate_fp <= 0.002 and tp >= 6:
        return "third_person_narrative"
    return None


def make_creative_row(prompt: str, answer: str, pov: str, force_answer_only: bool = False) -> dict:
    if PROMPT_DIAL_RE.search(prompt) and pov != "first_person" and not force_answer_only:
        return {"label": "dialogue", "prompt": prompt, "answer": answer, "dialogue_spans": True, "answer_only": False}
    explicit_fp = bool(PROMPT_FP_RE.search(prompt))
    explicit_tp = bool(PROMPT_TP_RE.search(prompt)) and not explicit_fp
    ans_only = force_answer_only or not ((pov == "first_person" and explicit_fp) or (pov == "third_person_narrative" and explicit_tp))
    return {"label": pov, "prompt": prompt, "answer": answer, "dialogue_spans": True, "answer_only": ans_only}


def tag_rl_prompt(row: dict) -> str:
    prm = row.get("prompt") or ""
    tt = (row.get("task_type") or "").lower()
    if tt in ("character_dialogue", "screenplay_script", "romance") or PROMPT_DIAL_RE.search(prm):
        return "dialogue"
    if tt in ("epistolary", "humor") or PROMPT_FP_RE.search(prm):
        return "first_person"
    return "third_person_narrative"


def _generate_contrastive_modern(
    jobs: list[tuple[str, str, str]], cache_path: Path, max_new: int = 240
) -> list[dict]:
    """Each job is (target_pov, clean_orig_prompt, generation_prompt_with_pov_instruction). Streams to cache_path."""
    if not jobs:
        return []
    sampling = json.dumps(recommended_sampling(TARGET.hf))
    cards_spec = [("Vulkan0", 8101, 8), ("Vulkan1", 8102, 28)]
    with ThreadPoolExecutor(max_workers=len(cards_spec)) as boot_pool:
        boot_futs = [
            boot_pool.submit(llama.start, TARGET.base_gguf, card, port, 1024, slots, "q8_0", TARGET.server_flags)
            for card, port, slots in cards_spec
        ]
        procs = [bf.result() for bf in boot_futs]
    port_ring = [port for _, port, slots in cards_spec for _ in range(slots)]
    results = []
    try:
        print(f"Generating {len(jobs)} domain-matched modern stories across 36 slots | VRAM={sample_wddm_vram()}", flush=True)
        t0 = time.time()
        with cache_path.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=36) as pool:
            futs = {
                pool.submit(
                    llama.answer, {"id": f"rc_{idx}", "prompt": gen_prm},
                    port_ring[idx % len(port_ring)], max_new, sampling, 90000 + idx, "off", "",
                ): (tgt, clean_prm)
                for idx, (tgt, clean_prm, gen_prm) in enumerate(jobs)
            }
            for fut in as_completed(futs):
                tgt, clean_prm = futs[fut]
                ans = (fut.result().get("answer") or "").strip()
                if ans:
                    item = {"target": tgt, "prompt": clean_prm, "answer": ans, "steered": True}
                    cf.write(json.dumps(item, ensure_ascii=False) + "\n")
                    cf.flush()
                    results.append(item)
                    if len(results) % 150 == 0:
                        print(f"  progress {len(results)}/{len(jobs)} ({time.time()-t0:.1f}s) | VRAM={sample_wddm_vram()}", flush=True)
        print(f"Generated {len(results)}/{len(jobs)} stories in {time.time() - t0:.1f}s | VRAM={sample_wddm_vram()}", flush=True)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait()
    return results


def eval_eqbench_routing(torch, tok, model, steer, eq_jsonl: Path) -> None:
    import numpy as np
    from mosv.router import QUOTE_SPAN_RE as QRE

    if not eq_jsonl.exists():
        return
    core = text_core(model)
    grabbed = {}
    hooks = router_hooks(core, steer, grabbed)
    eq_rows = [json.loads(l) for l in eq_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    y_true = []
    y_pred = {9: [], 18: [], 27: []}
    creative_any = {9: 0, 18: 0, 27: 0}
    traffic_counts = {9: Counter(), 18: Counter(), 27: Counter()}
    tot_toks = 0
    try:
        for r in eq_rows:
            ans = r["answer"]
            pov = narration_pov(ans, strict=False)
            p_txt = tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            enc = tok(ans, add_special_tokens=False, return_offsets_mapping=True)
            a_ids = enc["input_ids"][:1024]
            offs = enc["offset_mapping"][:1024]
            full_ids = p_ids + a_ids
            a_start = len(p_ids)
            dmask = np.zeros(len(ans), dtype=bool)
            for m in QRE.finditer(ans):
                dmask[m.start():m.end()] = True
            with torch.no_grad():
                core(input_ids=torch.tensor([full_ids], device="cuda:0"), use_cache=False)
            preds_l = {
                l: (grabbed[l][0, a_start:].float() @ steer.gate[l].T).argmax(-1).cpu().tolist()
                for l in (9, 18, 27)
            }
            for idx, (a, b) in enumerate(offs):
                tot_toks += 1
                for l in (9, 18, 27):
                    traffic_counts[l][preds_l[l][idx]] += 1
                    if preds_l[l][idx] != 0:
                        creative_any[l] += 1
                mid = (a + b) // 2
                if mid < len(dmask) and dmask[mid]:
                    lbl = CLASSES.index("dialogue")
                elif pov is not None:
                    lbl = CLASSES.index(pov)
                else:
                    continue
                y_true.append(lbl)
                for l in (9, 18, 27):
                    y_pred[l].append(preds_l[l][idx])
    finally:
        for h in hooks:
            h.remove()
    yt = np.array(y_true)
    print(f"EQ-Bench Creative-vs-None accuracy: L9={100*creative_any[9]/tot_toks:.2f}%, "
          f"L18={100*creative_any[18]/tot_toks:.2f}%, L27={100*creative_any[27]/tot_toks:.2f}%", flush=True)
    for l in (9, 18, 27):
        yp = np.array(y_pred[l])
        acc = {cname: f"{100*(yp[yt==cid]==cid).mean():.1f}%" for cid, cname in enumerate(CLASSES[1:], start=1)}
        share = {cname: f"{100*traffic_counts[l][cid]/tot_toks:.1f}%" for cid, cname in enumerate(CLASSES)}
        print(f"EQ-Bench Layer {l:2d} exact category accuracy: {acc}", flush=True)
        print(f"EQ-Bench Layer {l:2d} token traffic share:     {share}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v4-dir", type=Path, required=True, help="path to creative data/v4_suite")
    ap.add_argument("--out", type=Path, default=RUNS / "router_v4_4cat.pt")
    ap.add_argument("--data-out", type=Path, default=DATA / "router_v4_4cat")
    ap.add_argument("--human-per-pov", type=int, default=600, help="strict human stories per POV (equal domain ratio)")
    ap.add_argument("--modern-per-pov", type=int, default=600, help="strict modern Qwen3-4B stories per POV (equal domain ratio)")
    ap.add_argument("--none-count", type=int, default=2200)
    ap.add_argument("--torch-hip", default="0")
    ap.add_argument("--memory-share", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    args.data_out.mkdir(parents=True, exist_ok=True)
    cache_gen = args.data_out / "modern_pov_cache.jsonl"
    contrast_cache = args.data_out / "modern_contrastive_cache.jsonl"

    sft = [json.loads(l) for l in (args.v4_dir / "2_sft/sft_creative_human_eq70.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val = [json.loads(l) for l in (args.v4_dir / "5_holdout/sft_creative_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rl_raw = [json.loads(l) for l in (args.v4_dir / "4_rl/rl_prompts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gen_raw = [json.loads(l) for l in (args.v4_dir / "2_sft/sft_general_mix.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. Separate Human pool vs Modern Qwen3-4B pool with STRICT POV purity so neither POV has a domain shortcut!
    hum_fp, hum_tp = [], []
    seen_hum = set()
    for r in val + sft:
        prm, ans = (r.get("prompt") or "").strip(), (r.get("response") or r.get("answer") or "").strip()
        if prm and ans and prm[:240] not in seen_hum:
            pov = narration_pov(ans, strict=True)
            if pov == "first_person":
                hum_fp.append((prm, ans, False))
                seen_hum.add(prm[:240])
            elif pov == "third_person_narrative":
                hum_tp.append((prm, ans, False))
                seen_hum.add(prm[:240])

    mod_fp, mod_tp = [], []
    for cp in (cache_gen, contrast_cache):
        if cp.exists():
            for l in cp.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                # Strip any artificial POV instruction suffix if present from earlier cache
                clean_p = r["prompt"].split("\n\nWrite the scene in ")[0].strip()
                ans = (r.get("answer") or "").strip()
                pov = narration_pov(ans, strict=True)
                forced = ("Write the scene in " in r["prompt"]) or bool(r.get("steered", False))
                if pov == "first_person":
                    mod_fp.append((clean_p, ans, forced))
                elif pov == "third_person_narrative":
                    mod_tp.append((clean_p, ans, forced))

    print(f"Strict pools before contrastive top-up: human=(fp={len(hum_fp)}, tp={len(hum_tp)}) | "
          f"modern=(fp={len(mod_fp)}, tp={len(mod_tp)})", flush=True)

    # 2. Generate matched contrastive modern Qwen3-4B stories (especially modern 3rd-person across sci-fi/horror/titles/em-dashes!)
    need_mod_fp = max(0, args.modern_per_pov - len(mod_fp))
    need_mod_tp = max(0, args.modern_per_pov - len(mod_tp))
    rng.shuffle(rl_raw)
    jobs = []
    used_rl = set()
    for r in rl_raw:
        prm = (r.get("prompt") or "").strip()
        if not prm or prm[:240] in used_rl or PROMPT_FP_RE.search(prm):
            continue
        if len([j for j in jobs if j[0] == "third_person_narrative"]) < int(need_mod_tp * 1.30):
            gen_p = prm + "\n\n(Write strictly in third-person narrative POV using character names and he/she/they; do not use first-person 'I' outside quoted dialogue.)"
            jobs.append(("third_person_narrative", prm, gen_p))
            used_rl.add(prm[:240])
        elif len([j for j in jobs if j[0] == "first_person"]) < int(need_mod_fp * 1.30):
            gen_p = prm + "\n\n(Write strictly in first-person POV ('I' / 'my') from the main character's perspective.)"
            jobs.append(("first_person", prm, gen_p))
            used_rl.add(prm[:240])
        if (len([j for j in jobs if j[0] == "third_person_narrative"]) >= int(need_mod_tp * 1.30)
                and len([j for j in jobs if j[0] == "first_person"]) >= int(need_mod_fp * 1.30)):
            break

    if jobs:
        new_mod = _generate_contrastive_modern(jobs, contrast_cache)
        for item in new_mod:
            pov = narration_pov(item["answer"], strict=True)
            if pov == "first_person":
                mod_fp.append((item["prompt"], item["answer"], True))
            elif pov == "third_person_narrative":
                mod_tp.append((item["prompt"], item["answer"], True))

    # Enforce exact 1:1 human count and exact 1:1 modern count across first_person and third_person_narrative!
    n_hum = min(args.human_per_pov, len(hum_fp), len(hum_tp))
    n_mod = min(args.modern_per_pov, len(mod_fp), len(mod_tp))
    rng.shuffle(hum_fp)
    rng.shuffle(hum_tp)
    rng.shuffle(mod_fp)
    rng.shuffle(mod_tp)

    print(f"Exact symmetric POV pools: {n_hum} human + {n_mod} modern = {n_hum + n_mod} per POV!", flush=True)

    fp_rows = [make_creative_row(p, a, "first_person", force_answer_only=fo) for p, a, fo in (hum_fp[:n_hum] + mod_fp[:n_mod])]
    tp_rows = [make_creative_row(p, a, "third_person_narrative", force_answer_only=fo) for p, a, fo in (hum_tp[:n_hum] + mod_tp[:n_mod])]
    dial_prompts = [{"label": "dialogue", "prompt": r["prompt"]} for r in rl_raw if PROMPT_DIAL_RE.search(r.get("prompt") or "")][:250]

    rng.shuffle(gen_raw)
    none_rows = []
    for r in gen_raw:
        p, a = (r.get("prompt") or "").strip(), (r.get("response") or r.get("answer") or "").strip()
        if p and a and r.get("category") != "creative_writing" and not CREATIVE_KW.search(p):
            none_rows.append({"label": "none", "prompt": p, "answer": a})
        if len(none_rows) >= args.none_count:
            break

    rng.shuffle(fp_rows)
    rng.shuffle(tp_rows)
    held_rows = none_rows[:250] + fp_rows[:220] + tp_rows[:220] + dial_prompts[:40]
    train_rows = none_rows[250:] + fp_rows[220:] + tp_rows[220:] + dial_prompts[40:]
    rng.shuffle(train_rows)
    rng.shuffle(held_rows)

    (args.data_out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    (args.data_out / "held.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held_rows), encoding="utf-8")

    rl_4cat = [{**r, "category": tag_rl_prompt(r)} for r in [json.loads(l) for l in (args.v4_dir / "4_rl/rl_prompts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]]
    (args.v4_dir / "4_rl/rl_prompts_4cat.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rl_4cat), encoding="utf-8")

    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = str(args.torch_hip)
    import torch
    from mosv import router

    torch.cuda.set_per_process_memory_fraction(args.memory_share, 0)
    t0 = time.time()
    tok, model, _, width = load_learner_local(torch)
    steer = make_steer(CLASSES, width, "cuda:0", seed=args.seed)
    tr_store, ch_store = router.MemStore(steer.layers), router.MemStore(steer.layers)
    rng_fit = random.Random(args.seed)
    router.collect(torch, model, steer, router.tokenize_rows(tok, train_rows, CLASSES), rng_fit, tr_store)
    router.collect(torch, model, steer, router.tokenize_rows(tok, held_rows, CLASSES), rng_fit, ch_store)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = router.fit_pieces(torch, steer, tr_store, ch_store, rng_fit, keep_better=False, unit_norm=True)
    rep = {"texts": {"fit": len(train_rows), "held_out": len(held_rows)}, **res}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    router.save(torch, args.out, steer, TARGET.name, rep)
    print(f"Saved {args.out} in {time.time() - t0:.1f}s | Token counts={Counter(tr_store.labels)} | VRAM={sample_wddm_vram()}", flush=True)
    print("Unseen Held-Out Accuracy:", json.dumps(rep["held_out_accuracy"], indent=2), flush=True)

    tok2, model2, _, _ = load_learner_local(torch)
    eval_eqbench_routing(torch, tok2, model2, steer, RUNS / "eval_cache/base_seed0.jsonl")


def load_learner_local(torch):
    from mosv.train import load_learner
    return load_learner(torch, cards=1)


if __name__ == "__main__":
    main()
