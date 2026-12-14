"""MoSV v2 Stages: fast CPT, SFT, and DPO trainers for MoSV experts (base model stays 100% frozen)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from mosv.config import path as cfg_path
from mosv.core import Log, build_policy_batch, logits, policy_backward, text_core, token_chunks
from mosv.files import RUNS, read_rows
from mosv.grpo import load_or_project_router
from mosv.model import TARGET, build_gguf, make_steer, need, strength
from mosv.train import MAX_GRAD_NORM, MEMORY_SHARE, load_learner


def dpo_loss_fn(torch, lp_c, lp_r, ref_c, ref_r, beta: float = 0.1):
    """Standard DPO loss: -log sigmoid(beta * ((lp_c - ref_c) - (lp_r - ref_r)))."""
    logits_diff = (lp_c - ref_c) - (lp_r - ref_r)
    return -torch.nn.functional.logsigmoid(beta * logits_diff)


def _seq_logp(torch, model, softcap, p_ids: list[int], a_ids: list[int], device: str = "cuda:0"):
    batch = build_policy_batch(torch, [p_ids], [a_ids], 0, device)
    hidden = text_core(model)(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                              use_cache=False).last_hidden_state
    sel = hidden[batch["rows"], batch["cols"]]
    total = torch.zeros((), device=device, dtype=torch.float32)
    for s in range(0, sel.shape[0], 512):
        idx = torch.arange(s, min(s + 512, sel.shape[0]), device=device)
        lp = torch.log_softmax(logits(model, sel[idx], softcap), dim=-1)
        total = total + lp.gather(1, batch["targets"][idx].unsqueeze(1)).squeeze(1).sum()
    return total


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", required=True, choices=["cpt", "sft", "dpo"])
    p.add_argument("--run", required=True)
    p.add_argument("--data", type=Path, required=True, help="jsonl file for the chosen stage")
    p.add_argument("--checkpoint", type=Path, default=None, help="optional starting steer checkpoint (.pt)")
    p.add_argument("--router", type=Path, default=None, help="router.pt (adopts multi-expert classes automatically unless --classes given)")
    p.add_argument("--classes", nargs="+", default=None)
    p.add_argument("--max-items", type=int, default=600)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-pairs", type=int, default=16)
    p.add_argument("--chunk-tokens", type=int, default=4096)
    p.add_argument("--max-seq-tokens", type=int, default=1536)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--w2-lr", type=float, default=1e-3)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--memory-share", type=float, default=MEMORY_SHARE)
    p.add_argument("--torch-hip", default="0", help="PyTorch HIP device index (0 = headless RX 9070 XT)")
    p.add_argument("--export-gguf", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = args.torch_hip
    import torch

    torch.cuda.set_per_process_memory_fraction(args.memory_share, 0)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir)
    rows = read_rows(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[:args.max_items]

    need(TARGET.hf)
    tok, model, softcap, width = load_learner(torch, cards=1)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        st = saved["steer"]
        steer = make_steer(list(st["classes"]), width, "cuda:0", ff=st["ff"], seed=args.seed)
        steer.load(st)
    else:
        if args.classes:
            classes = list(args.classes)
        elif args.router:
            r_meta = torch.load(args.router, map_location="cpu", weights_only=False)
            classes = list(r_meta["classes"])
        else:
            classes = ["none", "story"]
        steer = make_steer(classes, width, "cuda:0", seed=args.seed)
        if args.router:
            load_or_project_router(torch, args.router, steer, TARGET.name)
    steer.attach(model)

    w2s = [e["w2"] for e in steer.experts.values() if "w2" in e]
    rest = [t for t in steer.parameters() if all(t is not w for w in w2s)]
    groups = [{"params": rest, "lr": args.lr}] + ([{"params": w2s, "lr": args.w2_lr}] if w2s else [])
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    stop_id = tok.convert_tokens_to_ids(TARGET.stop)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    CPT_PROMPTS = (
        "Write a literary fiction passage.",
        "Continue the novel scene naturally.",
        "Write the next scene of the story.",
        "Draft a vivid narrative passage.",
    )

    log.write("log.jsonl", event="stage_start", stage=args.stage, items=len(rows), epochs=args.epochs)

    if args.stage in ("cpt", "sft"):
        pairs = []
        for idx_r, r in enumerate(rows):
            if args.stage == "cpt":
                # Trim cleanly on paragraph/sentence boundary so it fits max_seq_tokens WITH Qwen chat tags + <|im_end|>
                c_prompt = CPT_PROMPTS[idx_r % len(CPT_PROMPTS)]
                p_txt = tok.apply_chat_template([{"role": "user", "content": c_prompt}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
                p_ids = tok.encode(p_txt, add_special_tokens=False)
                budget = args.max_seq_tokens - len(p_ids) - 1
                if budget < 64:
                    continue
                paras = [p.strip() for p in r["text"].split("\n\n") if p.strip()]
                kept, used = [], 0
                for para in paras:
                    n_tok = len(tok.encode(para, add_special_tokens=False)) + 2
                    if used + n_tok > budget and kept:
                        break
                    if n_tok <= budget:
                        kept.append(para)
                        used += n_tok
                clean_txt = "\n\n".join(kept) if kept else r["text"]
                ids = tok.encode(clean_txt, add_special_tokens=False)[:budget]
                if len(ids) >= 32:
                    pairs.append((p_ids, ids + [stop_id]))
            else:
                p_txt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
                p_ids = tok.encode(p_txt, add_special_tokens=False)
                a_ids = tok.encode(r["answer"], add_special_tokens=False) + [stop_id]
                if len(p_ids) + len(a_ids) <= args.max_seq_tokens:
                    pairs.append((p_ids, a_ids))

        for ep in range(1, args.epochs + 1):
            rng.shuffle(pairs)
            for b_start in range(0, len(pairs), args.batch_pairs):
                t0 = time.time()
                batch_p = pairs[b_start:b_start + args.batch_pairs]
                lengths = [len(p) + len(a) for p, a in batch_p]
                total_toks = sum(len(a) for _, a in batch_p)
                opt.zero_grad(set_to_none=True)
                loss_val = 0.0
                for part in token_chunks(list(range(len(batch_p))), lengths, args.chunk_tokens):
                    b = build_policy_batch(torch, [batch_p[i][0] for i in part],
                                           [batch_p[i][1] for i in part], pad_id, "cuda:0")
                    loss_val += policy_backward(model, softcap, b, torch.ones(len(part)), total_toks)
                torch.nn.utils.clip_grad_norm_(steer.parameters(), MAX_GRAD_NORM)
                opt.step()
                if hasattr(steer, "clamp_norms_"):
                    steer.clamp_norms_()
                log.write("log.jsonl", event="step", stage=args.stage, epoch=ep,
                          batch=b_start // args.batch_pairs + 1, loss=round(loss_val, 4),
                          seconds=round(time.time() - t0, 2), **strength(steer))

    elif args.stage == "dpo":
        dpo_items = []
        for r in rows:
            p_txt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            c_ids = tok.encode(r["chosen"], add_special_tokens=False) + [stop_id]
            r_ids = tok.encode(r["rejected"], add_special_tokens=False) + [stop_id]
            if len(p_ids) + max(len(c_ids), len(r_ids)) <= args.max_seq_tokens:
                dpo_items.append((p_ids, c_ids, r_ids))

        # Cache reference logprobs before updating steer (if fresh steer, down=0 == base)
        ref_scores = []
        with torch.no_grad():
            for p_ids, c_ids, r_ids in dpo_items:
                rc = float(_seq_logp(torch, model, softcap, p_ids, c_ids).detach().cpu())
                rr = float(_seq_logp(torch, model, softcap, p_ids, r_ids).detach().cpu())
                ref_scores.append((rc, rr))

        for ep in range(1, args.epochs + 1):
            order = list(range(len(dpo_items)))
            rng.shuffle(order)
            for b_start in range(0, len(order), args.batch_pairs):
                t0 = time.time()
                sub = order[b_start:b_start + args.batch_pairs]
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for idx in sub:
                    p_ids, c_ids, r_ids = dpo_items[idx]
                    rc, rr = ref_scores[idx]
                    lp_c = _seq_logp(torch, model, softcap, p_ids, c_ids)
                    lp_r = _seq_logp(torch, model, softcap, p_ids, r_ids)
                    loss = dpo_loss_fn(torch, lp_c, lp_r, rc, rr, args.dpo_beta) / len(sub)
                    if loss.requires_grad:
                        loss.backward()
                    loss_sum += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(steer.parameters(), MAX_GRAD_NORM)
                opt.step()
                if hasattr(steer, "clamp_norms_"):
                    steer.clamp_norms_()
                log.write("log.jsonl", event="step", stage="dpo", epoch=ep,
                          batch=b_start // args.batch_pairs + 1, loss=round(loss_sum, 4),
                          seconds=round(time.time() - t0, 2), **strength(steer))

    ckpt_path = run_dir / f"steer_{args.stage}_final.pt"
    torch.save({"steer": steer.state(), "stage": args.stage}, ckpt_path)
    if args.export_gguf:
        gguf_py = str(cfg_path("tools", "gguf_py", "llama.cpp/gguf-py"))
        if gguf_py not in sys.path:
            sys.path.insert(0, gguf_py)
        build_gguf(steer, run_dir / f"{args.run}.gguf")


if __name__ == "__main__":
    main()
