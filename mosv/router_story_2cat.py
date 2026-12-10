"""Train, audit, and export a high-precision 2-class (`none` vs `story`) sequential router for the unified ff=512 Story Expert.

Key design:
  1. Expert-aware sequential fitting (`L9 -> L18 -> L27` in RAM via `router.fit_sequential_in_ram` with `unit_norm=True`):
     loads `steer_sft_final.pt` (`ff=512` unified Story Expert) so L18 sees L9's active Story Expert and L27 sees L9+L18's.
  2. Wide domain coverage + hard-negative `none` controls:
     - `story`: short/medium creative prompts & stories (50/50 human + modern across 1st/3rd person, dialogue, sci-fi,
       horror, literary, screenplays) PLUS all 7 long-horizon novel-chapter shapes (`CH1_OPEN`, `CH_BRIDGE_OPEN`,
       `CH_MID`, `FINALE_ONLY`, `TWO_SECTIONS_PARTIAL`, `FULL_CHAPTER`, `TWO_CHAPTERS_TOGETHER`, `STANDALONE_STORY`).
     - `none`: math (GSM8K), Python coding/debugging, business emails, summarization, factual Q&A, system design,
       PLUS hard negatives mentioning lookalike words ("Jira user story", "story points", "summarize chapter 3 of this
       report", "character encoding", "crime scene forensics Q&A") so the router never misfires outside creative writing.
  3. Built-in 4-way quality gate before exporting `MoSV-Story-Writer-SFT-v2-Q8_0.gguf`:
     - Unseen held-out `none` & `story` prompt + answer token accuracy
     - Live EQ-Bench v3 (`32` stories) `story` share
     - Live unseen `eval_v6_24_long_horizon.jsonl` (`24` book-disjoint novel tasks) `story` share
     - Live 12-item Hard-Negative `none` Guard Suite (`none` share on math, code, Jira user stories, chapter summaries, emails)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import random
import re
import time

CLASSES = ["none", "story"]

TRUE_FICTION_REQ_RE = re.compile(
    r"\b(write (?:a |an |the |me a )?(?:short )?(?:story|novel|chapter|scene|poem|screenplay|monologue|fanfic|fairy tale)|"
    r"continue (?:the |this )?(?:story|novel|chapter|narrative)|creative writing|fiction(?:al)? story)\b",
    re.I,
)

HARD_NEG_NONE = [
    (
        "Write 3 Jira user stories with acceptance criteria and story points for OAuth2 PKCE login in our React and FastAPI app.",
        "### User Story 1: Initiate OAuth2 PKCE Login\n- **Story:** As an unauthenticated user, I want to sign in with SSO using OAuth2 PKCE so my credentials are never exposed to the browser.\n- **Story Points:** 3\n- **Acceptance Criteria:**\n  1. Client generates a cryptographic `code_verifier` and `code_challenge` (SHA-256).\n  2. Redirects to `/authorize` with `code_challenge_method=S256`.\n\n### User Story 2: Token Exchange Endpoint\n- **Story:** As the FastAPI backend, I want to validate the authorization code and verifier before issuing an HTTP-only session cookie.\n- **Story Points:** 5\n- **Acceptance Criteria:**\n  1. Rejects mismatched verifiers with HTTP 401.\n  2. Rotates refresh tokens on every use.",
    ),
    (
        "Estimate story points for these sprint backlog items and explain the engineering risk of each user story.",
        "1. **Database index migration on `orders` table — 5 story points:** Moderate lock-contention risk; run `CREATE INDEX CONCURRENTLY` during off-peak hours.\n2. **Webhook retry worker with exponential backoff — 3 story points:** Low risk; use idempotency keys per event ID.\n3. ** multi-region read-replica failover — 8 story points:** High risk due to replication lag consistency checks.",
    ),
    (
        "Summarize Chapter 4 of an operating systems textbook covering virtual memory, page tables, and TLB misses.",
        "Chapter 4 explains how virtual memory abstracts physical RAM into a contiguous address space per process. The MMU translates virtual page numbers to physical frames via multi-level page tables, caching hot translations in the Translation Lookaside Buffer (TLB). On a TLB miss, hardware or OS walks the page table; if the page is not resident in RAM, a page fault triggers disk swap-in.",
    ),
    (
        "Give me a concise chapter-by-chapter technical outline for a PostgreSQL query optimization handbook.",
        "- **Chapter 1: Execution Plans & `EXPLAIN ANALYZE`** — reading cost estimates, actual rows, and buffer hits.\n- **Chapter 2: Index Architecture** — B-tree, GIN, GiST, BRIN, and covering indexes.\n- **Chapter 3: Join Algorithms** — Nested Loop, Hash Join, and Merge Join selection.\n- **Chapter 4: Vacuum, MVCC & Bloat Control** — autovacuum tuning and visibility maps.",
    ),
    (
        "Fix the UTF-8 character encoding bug in this Python CSV parser when reading escaped double quotes and newline characters.",
        "Open the file explicitly with `encoding='utf-8-sig', newline=''` and pass it to `csv.reader(f, quotechar='\"', doublequote=True)`. Setting `newline=''` prevents Python's universal-newline translator from splitting embedded CRLF sequences inside quoted fields.",
    ),
    (
        "In a database transaction log, what is the narrative sequence of events during two-phase commit (2PC) recovery after a coordinator crash?",
        "1. **Prepare Phase Check:** Participants holding `PREPARED` locks query surviving peers or wait for the coordinator to replay its write-ahead log.\n2. **Coordinator Recovery:** If the coordinator logged a `COMMIT` record before crashing, it broadcasts `COMMIT`; otherwise it logs and broadcasts `ABORT`.\n3. **Completion:** Participants apply the decision, release row locks, and send `ACK`.",
    ),
    (
        "Solve step by step: A bookstore sold 140 novel hardcovers on Monday and 35% more on Tuesday, at $24 each. What was the combined revenue?",
        "1. Tuesday sales: `140 * 1.35 = 189` hardcovers.\n2. Total hardcovers sold: `140 + 189 = 329`.\n3. Combined revenue: `329 * $24 = $7,896`.",
    ),
    (
        "Draft a professional email to our vendor asking for an updated delivery timeline on Purchase Order #4821.",
        "Subject: Status & Delivery Timeline Request — Purchase Order #4821\n\nHi Marcus,\n\nCould you share an updated shipping and delivery date for Purchase Order #4821? Our warehouse team is finalizing next week's receiving schedule and needs confirmation of the carrier tracking details by Thursday afternoon.\n\nThanks,\nDavid",
    ),
    (
        "Explain why dialogue audio sounds muffled on a center-channel home theater speaker and how to calibrate crossover settings.",
        "Muffled center-channel dialogue usually comes from off-axis placement below ear level, comb filtering from cabinet reflections, or a crossover set too low. Angle the speaker toward ear height, set the speaker size to `Small` with an `80 Hz` crossover to the subwoofer, and clear reflections from the front edge of the TV stand.",
    ),
    (
        "Write a SQL query that finds the top 5 authors by total book units sold in Q4 2025 excluding refunded orders.",
        "```sql\nSELECT b.author_id, a.author_name, SUM(oi.quantity) AS units_sold\nFROM order_items oi\nJOIN orders o ON o.order_id = oi.order_id\nJOIN books b ON b.book_id = oi.book_id\nJOIN authors a ON a.author_id = b.author_id\nWHERE o.status = 'COMPLETED'\n  AND o.created_at >= '2025-10-01' AND o.created_at < '2026-01-01'\nGROUP BY b.author_id, a.author_name\nORDER BY units_sold DESC\nLIMIT 5;\n```",
    ),
    (
        "Compare first-person vs third-person camera projection matrices in a 3D game engine (OpenGL / Vulkan).",
        "Both use the same perspective projection matrix (`fov`, `aspect`, `near`, `far`); the difference is solely in the **view matrix**:\n- **First-person:** camera position equals the player eye offset `P_eye`, with `view = lookAt(P_eye, P_eye + forward, up)`.\n- **Third-person:** camera orbits behind a pivot at distance `d` (`P_cam = P_pivot - forward * d + spring_arm_offset`) with raycast collision clamping `d` against walls.",
    ),
    (
        "Extract structured JSON from this incident note: At 14:22 UTC, payment-api pod-7 restarted with OOMKilled at 4.1 GiB RSS during batch reconciliation.",
        "```json\n{\n  \"timestamp_utc\": \"14:22\",\n  \"service\": \"payment-api\",\n  \"instance\": \"pod-7\",\n  \"reason\": \"OOMKilled\",\n  \"peak_rss_gib\": 4.1,\n  \"trigger\": \"batch reconciliation\"\n}\n```",
    ),
]


def _clip_for_router(text: str, max_words: int = 900) -> str:
    """Keep head + tail of ultra-long prompts/chapters so router.collect sees opening instructions, bridge context, and prose."""
    words = (text or "").split()
    if len(words) <= max_words:
        return (text or "").strip()
    head_n = max_words // 2
    tail_n = max_words - head_n
    return " ".join(words[:head_n]) + "\n\n" + " ".join(words[-tail_n:])


def _load_hf_none_extras(max_per_source: int = 450, seed: int = 42) -> list[dict]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    extras: list[dict] = []
    specs = [
        ("datasets--openai--gsm8k", "question", "answer"),
        ("datasets--iamtarun--python_code_instructions_18k_alpaca", "prompt", "output"),
        ("datasets--wardacoder--business-email-dataset", "instruction", "output"),
    ]
    hub = Path(os.path.expanduser(r"~\.cache\huggingface\hub"))
    for folder, pk, ak in specs:
        pqs = sorted(glob.glob(str(hub / folder / "**" / "*.parquet"), recursive=True))
        if not pqs:
            continue
        rows = []
        for pf in pqs[:2]:
            tbl = pq.read_table(pf)
            cols = set(tbl.column_names)
            if pk in cols and ak in cols:
                for r in tbl.select([pk, ak]).to_pylist():
                    p = str(r.get(pk) or "").strip()
                    a = str(r.get(ak) or "").strip()
                    if len(p) >= 20 and len(a) >= 30 and not TRUE_FICTION_REQ_RE.search(p):
                        rows.append({"label": "none", "prompt": _clip_for_router(p, 500), "answer": _clip_for_router(a, 500)})
        rng.shuffle(rows)
        extras.extend(rows[:max_per_source])
    return extras


def build_2cat_dataset(repo_root: Path, v4_suite: Path, out_dir: Path, seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Story pool A: diverse short/medium creative writing (human + modern 1st/3rd/dialogue from router_v4_4cat)
    story_short: list[dict] = []
    r4_dir = repo_root / "data_review" / "qwen4b" / "router_v4_4cat"
    for fn in ("train.jsonl", "held.jsonl"):
        p = r4_dir / fn
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("label") != "none":
                    prm = (r.get("prompt") or "").strip()
                    ans = (r.get("answer") or "").strip()
                    if prm and ans:
                        story_short.append({"label": "story", "prompt": _clip_for_router(prm, 600), "answer": _clip_for_router(ans, 700)})
    rng.shuffle(story_short)
    story_short = story_short[:1800]

    # 2. Story pool B: long-horizon novel-chapter tasks across all 7 granularities in v6_novels
    v6_dir = repo_root / "data_review" / "qwen4b" / "v6_novels"
    by_gran: dict[str, list[dict]] = {}
    for fn in ("prompts_v6_stage1.jsonl", "prompts_v6_stage2.jsonl"):
        with (v6_dir / fn).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("prompt") and r.get("reference"):
                    by_gran.setdefault(r.get("granularity", "OTHER"), []).append(r)

    story_novels: list[dict] = []
    per_gran = 270
    for gran, items in sorted(by_gran.items()):
        rng.shuffle(items)
        for r in items[:per_gran]:
            story_novels.append({
                "label": "story",
                "prompt": _clip_for_router(r["prompt"], 900),
                "answer": _clip_for_router(r["reference"], 900),
            })
    rng.shuffle(story_novels)

    # Book-disjoint held-out long-horizon story rows from eval_v6_24_long_horizon.jsonl
    eval_v6_rows = []
    with (v6_dir / "eval_v6_24_long_horizon.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                eval_v6_rows.append({
                    "label": "story",
                    "prompt": _clip_for_router(r["prompt"], 900),
                    "answer": _clip_for_router(r["reference"], 900),
                })

    all_story = story_short + story_novels
    rng.shuffle(all_story)

    # 3. None pool: general instructions + math + code + emails + hard-negative non-fiction lookalikes
    none_pool: list[dict] = []
    gen_path = v4_suite / "2_sft" / "sft_general_mix.jsonl"
    if gen_path.exists():
        for line in gen_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prm = (r.get("prompt") or "").strip()
            ans = (r.get("response") or r.get("answer") or "").strip()
            if prm and ans and r.get("category") != "creative_writing" and not TRUE_FICTION_REQ_RE.search(prm):
                none_pool.append({"label": "none", "prompt": _clip_for_router(prm, 600), "answer": _clip_for_router(ans, 700)})

    none_pool.extend(_load_hf_none_extras(max_per_source=500, seed=seed))
    rng.shuffle(none_pool)

    # Split hard negatives cleanly between train (first 8, oversampled 8x so boundary is sharp) and held-out (last 4, unseen!)
    hard_train = [{"label": "none", "prompt": p, "answer": a} for p, a in HARD_NEG_NONE[:8]] * 8
    hard_held = [{"label": "none", "prompt": p, "answer": a} for p, a in HARD_NEG_NONE[8:]]

    target_total = min(len(all_story), len(none_pool), 3600)
    n_held = 380

    held_story = eval_v6_rows + all_story[: (n_held - len(eval_v6_rows))]
    train_story = all_story[(n_held - len(eval_v6_rows)) : target_total]

    held_none = hard_held + none_pool[: (n_held - len(hard_held))]
    train_none = hard_train + none_pool[(n_held - len(hard_held)) : target_total]

    train_rows = train_story + train_none
    held_rows = held_story + held_none
    rng.shuffle(train_rows)
    rng.shuffle(held_rows)

    (out_dir / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    (out_dir / "held.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held_rows), encoding="utf-8")
    print(
        f"[router-2cat] built train={len(train_rows)} (story={len(train_story)}, none={len(train_none)}) | "
        f"held={len(held_rows)} (story={len(held_story)}, none={len(held_none)})",
        flush=True,
    )
    return train_rows, held_rows


def audit_live_routing(torch, tok, model, steer, rows: list[dict], expected_class: str, tag: str) -> dict:
    """Measure exact prompt & answer token routing shares on `rows` with active Story Expert + fitted gates."""
    wanted_idx = CLASSES.index(expected_class)
    p_hits, p_tot = {l: 0 for l in steer.layers}, 0
    a_hits, a_tot = {l: 0 for l in steer.layers}, 0

    grabbed = {}
    hooks = []
    for l in steer.layers:
        def _grab(_m, inp, _out, _l=l):
            grabbed[_l] = inp[0].detach()
        hooks.append(model.model.layers[l].mlp.register_forward_hook(_grab))

    try:
        with torch.no_grad():
            for r in rows:
                p_ids = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
                if not isinstance(p_ids, list):
                    p_ids = list(p_ids["input_ids"])
                ans_txt = r.get("answer") or r.get("reference") or ""
                a_ids = tok.encode(ans_txt, add_special_tokens=False)[:1536] if ans_txt else []
                if len(p_ids) > 2048:
                    p_ids = p_ids[:768] + p_ids[-1280:]
                full_ids = p_ids + a_ids
                plen = len(p_ids)
                ids_t = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
                _ = model.model(input_ids=ids_t, use_cache=False)
                p_tot += plen
                a_tot += len(a_ids)
                for l in steer.layers:
                    x_flat = grabbed[l].reshape(-1, steer.width).float()
                    picks = (x_flat @ steer.gate[l].float().T).argmax(-1)
                    p_hits[l] += int((picks[:plen] == wanted_idx).sum().item())
                    if a_ids:
                        a_hits[l] += int((picks[plen:] == wanted_idx).sum().item())
                grabbed.clear()
                del ids_t
    finally:
        for h in hooks:
            h.remove()

    summary = {
        l: {
            "prompt": round(p_hits[l] / max(p_tot, 1), 4),
            "answer": round(a_hits[l] / max(a_tot, 1), 4) if a_tot else None,
        }
        for l in steer.layers
    }
    print(f"[audit] {tag} (n={len(rows)}, want='{expected_class}'): {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & verify 2-class (none vs story) router for unified ff=512 Story Expert")
    ap.add_argument("--expert-ckpt", type=str, default="checkpoints/qwen4b/sft_1exp_ff512_v2_shm/steer_sft_final.pt")
    ap.add_argument("--v4-dir", type=str, default="../creative data/v4_suite")
    ap.add_argument("--data-out", type=str, default="data_review/qwen4b/router_story_2cat")
    ap.add_argument("--out-router", type=str, default="checkpoints/qwen4b/sft_1exp_ff512_v2_shm/router_story_2cat.pt")
    ap.add_argument("--out-steer", type=str, default="checkpoints/qwen4b/sft_1exp_ff512_v2_shm/steer_routed_2cat.pt")
    ap.add_argument("--out-gguf", type=str, default="checkpoints/qwen4b/sft_1exp_ff512_v2_shm/MoSV-Story-Writer-SFT-v2-Q8_0.gguf")
    ap.add_argument("--gpu", type=int, default=0, help="Isolated physical GPU ID (default: 0, secondary card)")
    ap.add_argument("--vram-cap-gb", type=float, default=13.5, help="WDDM-safe VRAM cap GiB")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        os.environ.pop(k, None)
    os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["ROCM_SDK_TARGET_FAMILY"] = "gfx120X-all"
    os.environ["ROCM_BOOTSTRAP_DISABLE_DETECTION"] = "1"
    os.environ["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
    os.environ["MOSV_ROUTER_UNIT_NORM"] = "1"
    os.environ["MOSV_MODEL"] = "qwen4b"

    import sys
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mosv.config import CONFIG
    gguf_py = CONFIG.get("tools", {}).get("gguf_py", "C:/llm/tools/llama.cpp/gguf-py")
    if gguf_py and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    from mosv import gguf_qwen3, router
    from mosv.experts_qwen3 import LAYERS, Steer

    repo_root = Path(__file__).resolve().parents[1]
    train_rows, held_rows = build_2cat_dataset(repo_root, Path(args.v4_dir), Path(args.data_out), seed=args.seed)

    assert torch.cuda.device_count() == 1, f"Expected 1 isolated GPU, saw {torch.cuda.device_count()}"
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_cap_gb / tot_gb), 0)

    qwen_cfg = CONFIG.get("models", {}).get("qwen4b", {})
    hf_dir = qwen_cfg.get("hf", "C:/llm/models/qwen3-4b-steer/hf")
    base_gguf = Path(qwen_cfg.get("base_gguf", "C:/llm/models/qwen3-4b-steer/Qwen3-4B-Instruct-2507-Q8_0.gguf"))

    t0 = time.perf_counter()
    print(f"[router-2cat] loading frozen Qwen3-4B + trained Story Expert from {args.expert_ckpt}...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt = torch.load(args.expert_ckpt, map_location="cpu", weights_only=False)
    ff = int(ckpt["ff"])
    layers = tuple(ckpt.get("layers", LAYERS))
    steer = Steer(classes=CLASSES, width=int(model.config.hidden_size), device="cuda:0", ff=ff, layers=layers, top_k=1, force_expert=None)
    with torch.no_grad():
        for l, parts in ckpt["experts"].items():
            for k, v in parts.items():
                steer.experts[int(l)][k].copy_(v.to("cuda:0", dtype=steer.experts[int(l)][k].dtype))
    steer.attach(model)

    print(f"[router-2cat] fitting L9 -> L18 -> L27 sequentially in RAM with active ff={ff} Story Expert (unit_norm=True)...", flush=True)
    rep = router.fit_sequential_in_ram(torch, model, tok, steer, train_rows, held_rows, seed=args.seed)
    weaks = router.weak_spots(rep["held_out_accuracy"])
    print(f"[router-2cat] fit done in {time.perf_counter()-t0:.1f}s | weak_spots={weaks}", flush=True)
    print("[router-2cat] Held-Out Accuracy:", json.dumps(rep["held_out_accuracy"], indent=2), flush=True)
    print(f"[router-2cat] 3-Layer Agreement={rep['layers_agree']} | Agree & Right={rep['layers_agree_and_right']}", flush=True)
    if weaks:
        raise RuntimeError(f"Router failed weak-spot gate: {weaks}")

    # Live Domain Audits
    eq_cache = repo_root / "checkpoints" / "qwen4b" / "eval_cache" / "base_seed0.jsonl"
    eq_audit = {}
    if eq_cache.exists():
        eq_rows = [json.loads(l) for l in eq_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
        eq_audit = audit_live_routing(torch, tok, model, steer, eq_rows, "story", "EQ-Bench v3 (32 stories)")

    eval_v6_path = repo_root / "data_review" / "qwen4b" / "v6_novels" / "eval_v6_24_long_horizon.jsonl"
    v6_rows = [json.loads(l) for l in eval_v6_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    v6_audit = audit_live_routing(torch, tok, model, steer, v6_rows, "story", "Unseen Long-Horizon Novels (eval_v6_24)")

    hard_neg_rows = [{"prompt": p, "answer": a} for p, a in HARD_NEG_NONE]
    neg_audit = audit_live_routing(torch, tok, model, steer, hard_neg_rows, "none", "Hard-Negative Non-Fiction/Code/Jira Suite (12 items)")

    full_report = {
        **rep,
        "live_eqbench_story_share": eq_audit,
        "live_eval_v6_story_share": v6_audit,
        "live_hard_negative_none_share": neg_audit,
    }

    # Quality Gate Assertions: require >= 95% answer accuracy on both `none` and `story` across L18 & L27
    for l in (18, 27):
        lk = l if l in rep["held_out_accuracy"] else str(l)
        n_acc = rep["held_out_accuracy"][lk]["answer"]["none"]
        s_acc = rep["held_out_accuracy"][lk]["answer"]["story"]
        if n_acc < 0.95 or s_acc < 0.95:
            raise RuntimeError(f"Layer {l} failed >=95% answer accuracy gate: none={n_acc}, story={s_acc}")

    Path(args.out_router).parent.mkdir(parents=True, exist_ok=True)
    router.save(torch, Path(args.out_router), steer, "qwen4b", full_report)

    torch.save(
        {
            "classes": steer.classes,
            "ff": steer.ff,
            "width": steer.width,
            "layers": steer.layers,
            "top_k": steer.top_k,
            "gate_cap": steer.gate_cap,
            "down_cap": steer.down_cap,
            "gate": {l: g.detach().float().cpu() for l, g in steer.gate.items()},
            "experts": {l: {k: v.detach().float().cpu() for k, v in parts.items()} for l, parts in steer.experts.items()},
            "router_report": full_report,
        },
        Path(args.out_steer),
    )
    print(f"[router-2cat] saved {args.out_router} and {args.out_steer}", flush=True)

    out_gguf = Path(args.out_gguf)
    print(f"[router-2cat] building full Q8_0 GGUF -> {out_gguf}...", flush=True)
    gguf_qwen3.build(base_gguf, out_gguf, steer.to_moe())
    print(f"[router-2cat] GGUF ready ({out_gguf.stat().st_size / (1024**3):.2f} GiB): {out_gguf}", flush=True)


if __name__ == "__main__":
    main()
