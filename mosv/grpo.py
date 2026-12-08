"""MoSV v2 GRPO: 2-card rollout pool + live span-weighted comparative judge + clipped GRPO + KL.

Updates only MoSV experts (base transformer stays 100% frozen) using per-token weights derived
from story-level group advantages AND exact good_spans / bad_spans identified by the Judge.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mosv import answers, llama
from mosv.config import path as cfg_path
from mosv.core import Log, build_policy_batch, logits, recommended_sampling, text_core, token_chunks
from mosv.files import RUNS, read_rows
from mosv.model import TARGET, make_steer, need, strength
from mosv.reward_writing import (
    load_deepseek_key,
    local_judge_server,
    sample_wddm_vram,
    score_group_sync,
    span_token_weights,
)
from mosv.train import MAX_GRAD_NORM, MEMORY_SHARE, load_learner


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float]:
    """Normalize rewards within one prompt group to zero mean, unit std."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = var ** 0.5
    if std < eps:
        return [0.0 for _ in rewards]
    return [(r - mean) / (std + eps) for r in rewards]


def clipped_surrogate(logp_new, logp_old, adv, clip_eps: float = 0.2, kl_beta: float = 0.04, logp_ref=None):
    """PPO/GRPO clipped surrogate loss per token with reverse-KL anchor to frozen base."""
    import torch

    ratio = torch.exp((logp_new - logp_old).clamp(-10.0, 10.0))
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv)
    if logp_ref is not None and kl_beta > 0.0:
        delta = (logp_ref - logp_new).clamp(-10.0, 10.0)
        kl = torch.exp(delta) - delta - 1.0
        return pg_loss + kl_beta * kl
    return pg_loss


def load_or_project_router(torch, router_path: Path, steer, model_name: str) -> None:
    """Load router.pt into steer; if router has >2 classes and steer has 2 classes, average matching domain gates."""
    s = torch.load(router_path, map_location="cpu", weights_only=False)
    if s["model"] != model_name or list(s["layers"]) != list(steer.layers):
        raise SystemExit(f"{router_path} was fitted for {s['model']} layers {s['layers']}, expected {model_name} {steer.layers}")
    if s["classes"] == list(steer.classes):
        for l in steer.layers:
            steer.gate[l].copy_(s["gate"][l])
        return
    if len(steer.classes) == 2 and len(s["classes"]) > 2:
        target_cls = steer.classes[1]
        creative_tags = {"story", "prose", "narrative", "character", "dialogue", "world", "creative", "fiction"}
        src_non_none = [c.lower() for c in s["classes"][1:]]
        if target_cls.lower() in creative_tags and not any(any(t in c for t in creative_tags) for c in src_non_none):
            raise SystemExit(
                f"Refusing to project non-creative router {s['classes']} onto {steer.classes}: "
                f"that routes ~99.9% of creative tokens to 'none'. Fit a creative router first."
            )
        with torch.no_grad():
            for l in steer.layers:
                g = s["gate"][l]
                steer.gate[l][0].copy_(g[0])
                steer.gate[l][1].copy_(g[1:].mean(dim=0))
        return
    raise SystemExit(f"Cannot map router classes {s['classes']} into {steer.classes}")


def _start_writer_servers(gguf_path: Path, cards_spec: list[tuple[str, int, int]], slot_ctx: int) -> list:
    """Boot llama-server instances across all cards concurrently rather than waiting card-by-card."""
    if len(cards_spec) <= 1:
        return [llama.start(gguf_path, c, p, slot_ctx, s, "q8_0", TARGET.server_flags) for c, p, s in cards_spec]
    with ThreadPoolExecutor(max_workers=len(cards_spec)) as boot_pool:
        futs = [boot_pool.submit(llama.start, gguf_path, c, p, slot_ctx, s, "q8_0", TARGET.server_flags)
                for c, p, s in cards_spec]
        return [f.result() for f in futs]


def _generate_and_judge_wave(
    prompts: list[dict],
    gguf_path: Path,
    expert: str,
    group_size: int,
    max_new: int,
    sampling: str,
    seed_base: int,
    cards_spec: list[tuple[str, int, int]],
    judge_workers: int = 48,
    slot_ctx: int = 2048,
    judge: str = "deepseek",
    log: Log | None = None,
    wave_tag: str = "",
) -> tuple[list[dict], list[list[dict]]]:
    """Generate group_size rollouts per prompt across 1 or 2 GPUs, then judge (live for remote API, sequential zero-overlap for local 35B)."""
    use_local = judge == "local"
    total_slots = sum(s for _, _, s in cards_spec)
    port_ring = [port for _, port, slots in cards_spec for _ in range(slots)]

    raw_by_prompt: dict[int, list] = {i: [] for i in range(len(prompts))}
    scored_by_prompt: dict[int, list[dict]] = {}

    if use_local:
        # Phase 1: 2-GPU fast rollout generation, then cleanly exit writer servers before 35B judge loads
        t_gen = time.time()
        procs = _start_writer_servers(gguf_path, cards_spec, slot_ctx)
        try:
            with ThreadPoolExecutor(max_workers=total_slots) as gen_pool:
                gen_futs = {}
                req_idx = 0
                for p_idx, p in enumerate(prompts):
                    pid = p.get("id", f"p{p_idx}")
                    for g in range(group_size):
                        port = port_ring[req_idx % len(port_ring)]
                        req_idx += 1
                        rseed = answers.job_seed(seed_base, pid, "grpo", g)
                        fut = gen_pool.submit(
                            llama.answer, {"id": pid, "prompt": p["prompt"]}, port, max_new, sampling, rseed, "off", ""
                        )
                        gen_futs[fut] = (p_idx, g)
                for fut in as_completed(gen_futs):
                    p_idx, g = gen_futs[fut]
                    raw_by_prompt[p_idx].append((g, fut.result()))
            for p_idx in range(len(prompts)):
                raw_by_prompt[p_idx] = [item[1] for item in sorted(raw_by_prompt[p_idx], key=lambda x: x[0])]
            if log is not None:
                log.write("log.jsonl", event="wave_rollouts_done", wave=wave_tag, seconds=round(time.time() - t_gen, 2),
                          wddm_vram=sample_wddm_vram())
        finally:
            for proc in procs:
                proc.terminate()
            for proc in procs:
                proc.wait()

        # Phase 2: 2-GPU Qwen3.6-35B-A3B 6-slot comparative judging (24/76 split -> <9.1 GB on display GPU = zero spill)
        t_jdg = time.time()
        local_slots = 6
        with local_judge_server(slots=local_slots) as judge_url:
            with ThreadPoolExecutor(max_workers=local_slots) as j_pool:
                jfuts = {
                    j_pool.submit(
                        score_group_sync, prompts[p_idx]["prompt"], raw_by_prompt[p_idx],
                        expert, judge_url, "local", seed_base + p_idx,
                    ): p_idx
                    for p_idx in range(len(prompts))
                }
                for jf in as_completed(jfuts):
                    scored_by_prompt[jfuts[jf]] = jf.result()
            if log is not None:
                log.write("log.jsonl", event="wave_judge_done", wave=wave_tag, seconds=round(time.time() - t_jdg, 2),
                          wddm_vram=sample_wddm_vram())
    else:
        api_key = judge if judge.startswith(("http://", "https://")) else load_deepseek_key()
        workers = 4 if judge.startswith(("http://", "https://")) else judge_workers
        procs = _start_writer_servers(gguf_path, cards_spec, slot_ctx)
        judge_futs = {}
        try:
            with ThreadPoolExecutor(max_workers=total_slots) as gen_pool, ThreadPoolExecutor(max_workers=workers) as j_pool:
                gen_futs = {}
                req_idx = 0
                for p_idx, p in enumerate(prompts):
                    pid = p.get("id", f"p{p_idx}")
                    for g in range(group_size):
                        port = port_ring[req_idx % len(port_ring)]
                        req_idx += 1
                        rseed = answers.job_seed(seed_base, pid, "grpo", g)
                        fut = gen_pool.submit(
                            llama.answer, {"id": pid, "prompt": p["prompt"]}, port, max_new, sampling, rseed, "off", ""
                        )
                        gen_futs[fut] = (p_idx, g)

                for fut in as_completed(gen_futs):
                    p_idx, g = gen_futs[fut]
                    out = fut.result()
                    raw_by_prompt[p_idx].append((g, out))
                    if len(raw_by_prompt[p_idx]) == group_size:
                        ordered = [item[1] for item in sorted(raw_by_prompt[p_idx], key=lambda x: x[0])]
                        raw_by_prompt[p_idx] = ordered
                        jf = j_pool.submit(
                            score_group_sync, prompts[p_idx]["prompt"], ordered, expert, api_key, "deepseek-chat", seed_base + p_idx
                        )
                        judge_futs[jf] = p_idx

                for jf in as_completed(judge_futs):
                    p_idx = judge_futs[jf]
                    scored_by_prompt[p_idx] = jf.result()
        finally:
            for proc in procs:
                proc.terminate()
            for proc in procs:
                proc.wait()

    flat_outs = [out for p_idx in range(len(prompts)) for out in raw_by_prompt[p_idx]]
    grouped_scores = [scored_by_prompt[p_idx] for p_idx in range(len(prompts))]
    return flat_outs, grouped_scores


def _encode_scored_groups(tok, stop_id: int, prompts: list[dict], outs: list[dict], grouped_scores: list[list[dict]],
                          group_size: int, chunk_tokens: int) -> tuple[list[tuple], list[list[float]], list[float], int]:
    """Encode prompt/answer IDs and compute span-weighted per-token advantages (drops judge_fallback & tie groups)."""
    pair_items, tok_weights, mean_rewards = [], [], []
    dropped_fallbacks = 0
    for idx_p in range(len(prompts)):
        grp_outs = outs[idx_p * group_size:(idx_p + 1) * group_size]
        grp_scores = grouped_scores[idx_p]
        if any(s.get("judge_fallback") or s.get("note") == "judge_fallback" for s in grp_scores):
            dropped_fallbacks += 1
            continue
        rewards = [s["reward"] for s in grp_scores]
        advs = group_advantages(rewards)
        mean_rewards.append(sum(rewards) / len(rewards))
        if all(a == 0.0 for a in advs):
            continue
        for out, sc, adv in zip(grp_outs, grp_scores, advs):
            ans = out["answer"]
            if not ans.strip():
                continue
            clean_stop = out.get("finish") == "stop"
            p_text = tok.apply_chat_template([{"role": "user", "content": out["prompt"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
            p_ids = tok.encode(p_text, add_special_tokens=False)
            enc = tok(ans, add_special_tokens=False, return_offsets_mapping=True)
            a_ids = enc["input_ids"] + ([stop_id] if clean_stop else [])
            if not a_ids or len(p_ids) + len(a_ids) > chunk_tokens:
                continue
            offsets = list(enc["offset_mapping"])
            w = span_token_weights(ans, offsets, adv, sc.get("good_spans"), sc.get("bad_spans"))
            if clean_stop:
                # Reinforce <|im_end|> on winning clean stops; never punish it on losing clean stops
                w.append(adv * 0.35 if adv > 0.0 else 0.0)
            if all(v == 0.0 for v in w):
                continue
            pair_items.append((p_ids, a_ids))
            tok_weights.append(w)
    return pair_items, tok_weights, mean_rewards, dropped_fallbacks


HEAD_SLICE = 1024


def _target_logprobs(torch, model, hidden_slice, targets_slice, softcap: float):
    """Fused target log-probability without allocating a second [N, vocab] log_softmax buffer."""
    return -torch.nn.functional.cross_entropy(logits(model, hidden_slice, softcap), targets_slice, reduction="none")


def _compute_chunk_logprobs(torch, model, softcap, steer, pair_items, chunks, pad_id: int = 0,
                            dial_override: float | None = None) -> list:
    """Compute per-token logprobs across chunks, optionally overriding steer.dial (e.g. 0.0 for frozen base)."""
    saved_dial = getattr(steer, "dial", 1.0)
    if dial_override is not None and hasattr(steer, "dial"):
        steer.dial = float(dial_override)
    out = []
    try:
        with torch.no_grad():
            for part in chunks:
                batch = build_policy_batch(torch, [pair_items[i][0] for i in part],
                                           [pair_items[i][1] for i in part], pad_id, "cuda:0")
                attn_mask = None if TARGET.family == "qwen3" else batch["attention_mask"]
                hidden = text_core(model)(input_ids=batch["input_ids"], attention_mask=attn_mask,
                                          use_cache=False).last_hidden_state
                sel = hidden[batch["rows"], batch["cols"]]
                lp_parts = []
                for s in range(0, sel.shape[0], HEAD_SLICE):
                    e_idx = min(s + HEAD_SLICE, sel.shape[0])
                    lp_parts.append(_target_logprobs(torch, model, sel[s:e_idx], batch["targets"][s:e_idx], softcap).cpu())
                out.append(torch.cat(lp_parts, dim=0))
    finally:
        if dial_override is not None and hasattr(steer, "dial"):
            steer.dial = saved_dial
    return out


def _run_clipped_epochs(torch, model, softcap, steer, opt, pair_items, tok_weights, chunks, epochs, clip_eps, kl_beta,
                        pad_id: int = 0, log=None, event_prefix="pool_epoch", grad_accum_chunks: int = 4,
                        behavior_is_base: bool = True):
    """Run minibatch clipped GRPO + reverse-KL against true frozen base (ref_lp) and behavior policy (old_lp)."""
    if not chunks:
        return 0.0
    ref_lps = _compute_chunk_logprobs(torch, model, softcap, steer, pair_items, chunks, pad_id, dial_override=0.0)
    old_lps = ref_lps if behavior_is_base else _compute_chunk_logprobs(
        torch, model, softcap, steer, pair_items, chunks, pad_id, dial_override=None
    )

    grad_accum = max(1, int(grad_accum_chunks))
    ep_loss = 0.0
    for epoch in range(1, epochs + 1):
        te = time.time()
        order = list(range(len(chunks)))
        random.Random(1000 + epoch).shuffle(order)

        ep_loss_t = torch.zeros((), dtype=torch.float32, device="cuda:0")
        sum_ratio_t = torch.zeros((), dtype=torch.float32, device="cuda:0")
        sum_clip_t = torch.zeros((), dtype=torch.float32, device="cuda:0")
        sum_kl_t = torch.zeros((), dtype=torch.float32, device="cuda:0")
        n_diag_toks, n_steps = 0, 0
        for mb_start in range(0, len(order), grad_accum):
            mb_chunk_ids = order[mb_start:mb_start + grad_accum]
            mb_seq_count = max(1, sum(len(chunks[cid]) for cid in mb_chunk_ids))
            opt.zero_grad(set_to_none=True)

            for c_idx in mb_chunk_ids:
                part = chunks[c_idx]
                batch = build_policy_batch(torch, [pair_items[i][0] for i in part],
                                           [pair_items[i][1] for i in part], pad_id, "cuda:0")
                flat_w = torch.tensor([w for i in part for w in tok_weights[i]], dtype=torch.float32, device="cuda:0")
                # Per-sequence length normalisation: every rollout contributes equally regardless of length (M3)
                seq_scale = torch.tensor(
                    [1.0 / (mb_seq_count * max(1, len(pair_items[i][1]))) for i in part for _ in tok_weights[i]],
                    dtype=torch.float32, device="cuda:0",
                )
                old_lp = old_lps[c_idx].to("cuda:0")
                ref_lp = ref_lps[c_idx].to("cuda:0")
                attn_mask = None if TARGET.family == "qwen3" else batch["attention_mask"]
                hidden = text_core(model)(input_ids=batch["input_ids"], attention_mask=attn_mask,
                                          use_cache=False).last_hidden_state
                sel = hidden[batch["rows"], batch["cols"]]
                proxy = sel.detach().requires_grad_(True)
                for s in range(0, proxy.shape[0], HEAD_SLICE):
                    e_idx = min(s + HEAD_SLICE, proxy.shape[0])
                    tok_lp = _target_logprobs(torch, model, proxy[s:e_idx], batch["targets"][s:e_idx], softcap)
                    tok_loss = clipped_surrogate(tok_lp, old_lp[s:e_idx], flat_w[s:e_idx], clip_eps, kl_beta, ref_lp[s:e_idx])
                    loss = (tok_loss * seq_scale[s:e_idx]).sum()
                    loss.backward()
                    with torch.no_grad():
                        ep_loss_t += loss.detach()
                        rat = torch.exp((tok_lp.detach() - old_lp[s:e_idx]).clamp(-10.0, 10.0))
                        dlt = (ref_lp[s:e_idx] - tok_lp.detach()).clamp(-10.0, 10.0)
                        kl_t = torch.exp(dlt) - dlt - 1.0
                        sum_ratio_t += rat.sum()
                        sum_clip_t += ((rat < 1.0 - clip_eps) | (rat > 1.0 + clip_eps)).float().sum()
                        sum_kl_t += kl_t.sum()
                        n_diag_toks += int(e_idx - s)
                if sel.requires_grad and proxy.grad is not None:
                    sel.backward(proxy.grad)

            torch.nn.utils.clip_grad_norm_(steer.parameters(), MAX_GRAD_NORM)
            opt.step()
            if hasattr(steer, "clamp_norms_"):
                steer.clamp_norms_()
            n_steps += 1

        ep_loss = float(ep_loss_t.item()) / max(1, n_steps)
        if log is not None:
            denom = max(1, n_diag_toks)
            log.write(
                "log.jsonl", event=event_prefix, epoch=epoch, steps=n_steps, loss=round(ep_loss, 4),
                mean_ratio=round(float(sum_ratio_t.item()) / denom, 4),
                clip_frac=round(float(sum_clip_t.item()) / denom, 4),
                mean_kl=round(float(sum_kl_t.item()) / denom, 5),
                seconds=round(time.time() - te, 2), **strength(steer),
            )
    return ep_loss


def _opt_state_to_cpu(opt) -> dict:
    sd = opt.state_dict()
    for st in sd.get("state", {}).values():
        for k, v in list(st.items()):
            if hasattr(v, "cpu"):
                st[k] = v.detach().cpu()
    return sd


def _gpu_worker_main(job_path: Path) -> None:
    """Run clipped GRPO epochs in an isolated ROCm subprocess so process exit frees 100% of rocBLAS/MIOpen VRAM."""
    import pickle

    job = pickle.loads(job_path.read_bytes())
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = str(job["torch_hip"])
    import torch

    torch.cuda.set_per_process_memory_fraction(float(job["memory_share"]), 0)
    _, model, softcap, width = load_learner(torch, cards=1)
    st = job["steer"]
    steer = make_steer(list(st["classes"]), width, "cuda:0", ff=st["ff"], seed=int(job["seed"]))
    steer.load(st)
    steer.jitter = float(job.get("router_jitter", 0.0))
    steer.training_jitter = bool(job["behavior_is_base"]) and steer.jitter > 0.0
    steer.attach(model)

    w2s = [e["w2"] for e in steer.experts.values() if "w2" in e]
    rest = [t for t in steer.parameters() if all(t is not w for w in w2s)]
    groups = [{"params": rest, "lr": job["lr"]}] + ([{"params": w2s, "lr": job["w2_lr"]}] if w2s else [])
    opt = torch.optim.AdamW(groups, weight_decay=job["weight_decay"])
    if job.get("opt") is not None:
        opt.load_state_dict(job["opt"])

    log = Log(Path(job["run_dir"]))
    loss_val = _run_clipped_epochs(
        torch, model, softcap, steer, opt, job["pair_items"], job["tok_weights"], job["chunks"],
        job["epochs"], job["clip_eps"], job["kl_beta"], pad_id=job["pad_id"], log=log,
        event_prefix=job["event_prefix"], grad_accum_chunks=job["grad_accum_chunks"],
        behavior_is_base=job["behavior_is_base"],
    )
    out = {"steer": steer.state(), "opt": _opt_state_to_cpu(opt), "loss": float(loss_val)}
    torch.save(out, job_path)


def _dispatch_gpu_worker(run_dir: Path, args, steer, opt_state, pair_items, tok_weights, chunks,
                         epochs: int, pad_id: int, event_prefix: str, grad_accum_chunks: int,
                         behavior_is_base: bool) -> tuple[dict, float]:
    import pickle
    import torch

    job_path = run_dir / "_gpu_worker_job.bin"
    job = {
        "run_dir": str(run_dir),
        "torch_hip": args.torch_hip,
        "memory_share": args.memory_share,
        "seed": args.seed,
        "lr": args.lr,
        "w2_lr": args.w2_lr,
        "weight_decay": args.weight_decay,
        "steer": steer.state(),
        "opt": opt_state,
        "pair_items": pair_items,
        "tok_weights": tok_weights,
        "chunks": chunks,
        "epochs": epochs,
        "clip_eps": args.clip_eps,
        "kl_beta": args.kl_beta,
        "pad_id": pad_id,
        "event_prefix": event_prefix,
        "grad_accum_chunks": grad_accum_chunks,
        "behavior_is_base": behavior_is_base,
        "router_jitter": args.router_jitter,
    }
    job_path.write_bytes(pickle.dumps(job))
    env = {**os.environ, "MOSV_MODEL": TARGET.name, "HIP_VISIBLE_DEVICES": str(args.torch_hip),
           "CUDA_VISIBLE_DEVICES": str(args.torch_hip)}
    subprocess.run([sys.executable, "-m", "mosv.grpo", "--_gpu-worker", str(job_path)], env=env, check=True)
    res = torch.load(job_path, map_location="cpu", weights_only=False)
    job_path.unlink(missing_ok=True)
    steer.load(res["steer"])
    return res["opt"], float(res["loss"])


def _sample_stratified(rows: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Sample k prompts evenly across `category` (or `topic`) buckets when present; otherwise uniform sample."""
    k = min(k, len(rows))
    if k <= 0:
        return []
    key_name = "category" if any("category" in r for r in rows[:32]) else ("topic" if any("topic" in r for r in rows[:32]) else "")
    if not key_name:
        return rng.sample(rows, k)
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        buckets.setdefault(str(r.get(key_name) or "other"), []).append(r)
    if len(buckets) <= 1:
        return rng.sample(rows, k)
    cats = sorted(buckets)
    pools = {c: rng.sample(v, len(v)) for c, v in buckets.items()}
    picked = []
    idx = 0
    while len(picked) < k and any(pools.values()):
        c = cats[idx % len(cats)]
        idx += 1
        if pools[c]:
            picked.append(pools[c].pop())
    return picked


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="run name under checkpoints/<model>/")
    p.add_argument("--prompts", type=Path, required=True, help="jsonl of {topic, prompt} rows")
    p.add_argument("--expert", default="general", help="craft rubric: general | prose | narrative | character_dialogue | world_continuity")
    p.add_argument("--checkpoint", type=Path, default=None, help="optional starting steer checkpoint (.pt)")
    p.add_argument("--router", type=Path, default=None, help="router.pt (adopts multi-expert classes automatically unless --classes given)")
    p.add_argument("--classes", nargs="+", default=None, help="expert classes when starting fresh (defaults to router classes or ['none', 'story'])")
    p.add_argument("--group-size", type=int, default=4, help="rollouts G per prompt")
    p.add_argument("--pool-prompts", type=int, default=0, help="Phase A 2-card shared base pool prompts (0 = skip)")
    p.add_argument("--reuse-pool-scored", type=Path, default=None, help="reuse an existing pool_scored.jsonl for Phase A")
    p.add_argument("--pool-epochs", type=int, default=4, help="clipped GRPO epochs on Phase A pool")
    p.add_argument("--online-epochs", type=int, default=2, help="clipped GRPO epochs per online wave")
    p.add_argument("--grad-accum-chunks", type=int, default=4, help="chunks per AdamW step inside an epoch")
    p.add_argument("--prompts-per-step", type=int, default=16, help="prompts per online GRPO wave")
    p.add_argument("--steps", type=int, default=0, help="online GRPO waves (all clipped + KL)")
    p.add_argument("--cards", type=int, default=2, choices=[1, 2], help="1 or 2 GPUs for Phase A base pool")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--w2-lr", type=float, default=1e-3)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--chunk-tokens", type=int, default=4096)
    p.add_argument("--max-new", type=int, default=1200)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--memory-share", type=float, default=MEMORY_SHARE)
    p.add_argument("--torch-hip", default="0", help="PyTorch HIP device index (0 = headless RX 9070 XT)")
    p.add_argument("--writer-card", default="Vulkan0", help="llama.cpp device for online waves when sharing with PyTorch")
    p.add_argument("--writer-port", type=int, default=8111)
    p.add_argument("--judge", default="deepseek", help="deepseek | local (2-GPU Qwen3.6-35B-A3B zero-overlap) | http://...")
    p.add_argument("--router-top-k", type=int, default=0, help="active MoE slots per token (0 = auto: 2 for >=3 classes, 1 for 2 classes)")
    p.add_argument("--router-jitter", type=float, default=0.08, help="Phase A router logit Gaussian jitter (relative to logit std) to immunize experts")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--_gpu-worker" and argv is None:
        _gpu_worker_main(Path(sys.argv[2]))
        return
    args = parse_args(argv)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir)
    rows = read_rows(args.prompts)
    if not rows:
        raise SystemExit(f"no prompts in {args.prompts}")

    need(TARGET.hf, TARGET.base_gguf)
    sampling = json.dumps({**recommended_sampling(TARGET.hf), "temperature": 0.85})
    rng = random.Random(args.seed)

    pool_data = None
    slot_ctx = max(2048, args.max_new + 768)
    slot_caps = (6, 28)  # Vulkan0 stays <9.1 GB even at 4.6+ GB desktop load = zero spill
    two_card_spec = [(c, p, min(cap, s)) for (c, p), s, cap in zip(llama.CARDS[:args.cards], TARGET.slots[:args.cards], slot_caps)]
    if args.reuse_pool_scored is not None and args.reuse_pool_scored.exists():
        raw_pool = [json.loads(l) for l in args.reuse_pool_scored.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_groups = len(raw_pool) // args.group_size
        raw_pool = raw_pool[:n_groups * args.group_size]
        pool_prompts = [{"id": raw_pool[i * args.group_size].get("id", f"p{i}"),
                         "prompt": raw_pool[i * args.group_size]["prompt"]} for i in range(n_groups)]
        pool_outs = [{k: r[k] for k in ("id", "prompt", "answer", "tokens", "finish") if k in r} for r in raw_pool]
        pool_scores = [raw_pool[i * args.group_size:(i + 1) * args.group_size] for i in range(n_groups)]
        pool_data = (pool_prompts, pool_outs, pool_scores)
        log.write("log.jsonl", event="pool_reused", path=str(args.reuse_pool_scored), rollouts=len(pool_outs))
    elif args.pool_prompts > 0:
        t_pool = time.time()
        pool_prompts = _sample_stratified(rows, args.pool_prompts, rng)
        log.write("log.jsonl", event="pool_start", prompts=len(pool_prompts), cards=two_card_spec,
                  expert=args.expert, judge=args.judge)
        pool_outs, pool_scores = _generate_and_judge_wave(
            pool_prompts, TARGET.base_gguf, args.expert, args.group_size, args.max_new, sampling, args.seed,
            two_card_spec, slot_ctx=slot_ctx, judge=args.judge,
        )
        pool_data = (pool_prompts, pool_outs, pool_scores)
        mean_pool_r = sum(s["reward"] for grp in pool_scores for s in grp) / max(1, len(pool_outs))
        (run_dir / "pool_scored.jsonl").write_text(
            "\n".join(json.dumps({**o, **s}, ensure_ascii=False)
                      for o, s in zip(pool_outs, [x for g in pool_scores for x in g])) + "\n",
            encoding="utf-8",
        )
        log.write("log.jsonl", event="pool_done", rollouts=len(pool_outs), mean_reward=round(mean_pool_r, 4),
                  wddm_vram=sample_wddm_vram(), seconds=round(time.time() - t_pool, 2))

    use_isolated_worker = args.judge == "local"
    if use_isolated_worker:
        # Keep main orchestrator 100% off GPU so 2-GPU rollouts and 2-GPU 35B judge never share VRAM with rocBLAS contexts
        os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = args.torch_hip
    import torch
    from transformers import AutoConfig, AutoTokenizer

    opt_state = None
    if use_isolated_worker:
        tok = AutoTokenizer.from_pretrained(TARGET.hf)
        cfg = AutoConfig.from_pretrained(TARGET.hf)
        width = getattr(cfg, "text_config", cfg).hidden_size
        model, softcap, opt = None, 0.0, None
        steer_dev = "cpu"
    else:
        torch.cuda.set_per_process_memory_fraction(args.memory_share, 0)
        tok, model, softcap, width = load_learner(torch, cards=1)
        steer_dev = "cuda:0"

    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        st = saved["steer"]
        opt_state = saved.get("opt")
        classes = list(st["classes"])
        steer = make_steer(classes, width, steer_dev, ff=st["ff"], seed=args.seed)
        steer.load(st)
    else:
        if args.classes:
            classes = list(args.classes)
        elif args.router:
            r_meta = torch.load(args.router, map_location="cpu", weights_only=False)
            classes = list(r_meta["classes"])
        else:
            classes = ["none", "story"]
        steer = make_steer(classes, width, steer_dev, seed=args.seed)
        if args.router:
            load_or_project_router(torch, args.router, steer, TARGET.name)
    if hasattr(steer, "top_k"):
        if args.router_top_k > 0:
            steer.top_k = max(1, min(len(steer.classes), int(args.router_top_k)))
        elif not args.checkpoint and len(steer.classes) >= 3:
            steer.top_k = 2
    if hasattr(steer, "jitter"):
        steer.jitter = float(args.router_jitter)

    if not use_isolated_worker:
        steer.attach(model)
        w2s = [e["w2"] for e in steer.experts.values() if "w2" in e]
        rest = [t for t in steer.parameters() if all(t is not w for w in w2s)]
        groups = [{"params": rest, "lr": args.lr}] + ([{"params": w2s, "lr": args.w2_lr}] if w2s else [])
        opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        if opt_state is not None:
            opt.load_state_dict(opt_state)
    stop_id = tok.convert_tokens_to_ids(TARGET.stop)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    if pool_data is not None:
        pool_prompts, pool_outs, pool_scores = pool_data
        pair_items, tok_weights, _, n_fb = _encode_scored_groups(
            tok, stop_id, pool_prompts, pool_outs, pool_scores, args.group_size, args.chunk_tokens
        )
        if n_fb:
            log.write("log.jsonl", event="pool_judge_fallbacks_dropped", groups=n_fb)
        if pair_items:
            lengths = [len(p) + len(a) for p, a in pair_items]
            chunks = token_chunks(list(range(len(pair_items))), lengths, args.chunk_tokens)
            if use_isolated_worker:
                opt_state, _ = _dispatch_gpu_worker(
                    run_dir, args, steer, opt_state, pair_items, tok_weights, chunks,
                    args.pool_epochs, pad_id, "pool_epoch", args.grad_accum_chunks, True,
                )
            else:
                if hasattr(steer, "training_jitter"):
                    steer.training_jitter = steer.jitter > 0.0
                _run_clipped_epochs(torch, model, softcap, steer, opt, pair_items, tok_weights, chunks,
                                    args.pool_epochs, args.clip_eps, args.kl_beta, pad_id=pad_id, log=log,
                                    grad_accum_chunks=args.grad_accum_chunks, behavior_is_base=True)
                if hasattr(steer, "training_jitter"):
                    steer.training_jitter = False
                opt_state = _opt_state_to_cpu(opt)
            torch.save({"steer": steer.state(), "opt": opt_state, "step": 0}, run_dir / "steer_grpo_pool.pt")

    from mosv import model as mmod
    gguf_py = str(cfg_path("tools", "gguf_py", "llama.cpp/gguf-py"))
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    step_gguf = run_dir / "rollout_current.gguf"
    online_slots = min(14, TARGET.slots[0]) if TARGET.slots else 14
    for step in range(1, args.steps + 1):
        t0 = time.time()
        batch_prompts = _sample_stratified(rows, args.prompts_per_step, rng)
        mmod.build_gguf(steer, step_gguf, patch_inplace=True)
        wave_cards = two_card_spec if use_isolated_worker else [(args.writer_card, args.writer_port, online_slots)]
        outs, grouped_scores = _generate_and_judge_wave(
            batch_prompts, step_gguf, args.expert, args.group_size, args.max_new, sampling, args.seed + step,
            wave_cards, slot_ctx=slot_ctx, judge=args.judge, log=log, wave_tag=f"step_{step}",
        )
        pair_items, tok_weights, mean_rewards, n_fb = _encode_scored_groups(
            tok, stop_id, batch_prompts, outs, grouped_scores, args.group_size, args.chunk_tokens
        )
        loss_val = 0.0
        if pair_items:
            lengths = [len(p) + len(a) for p, a in pair_items]
            chunks = token_chunks(list(range(len(pair_items))), lengths, args.chunk_tokens)
            g_acc = max(1, min(args.grad_accum_chunks, len(chunks) // 2 or 1))
            if use_isolated_worker:
                opt_state, loss_val = _dispatch_gpu_worker(
                    run_dir, args, steer, opt_state, pair_items, tok_weights, chunks,
                    args.online_epochs, pad_id, f"online_step_{step}_epoch", g_acc, False,
                )
            else:
                loss_val = _run_clipped_epochs(
                    torch, model, softcap, steer, opt, pair_items, tok_weights, chunks,
                    args.online_epochs, args.clip_eps, args.kl_beta, pad_id=pad_id, log=log,
                    event_prefix=f"online_step_{step}_epoch", grad_accum_chunks=g_acc,
                    behavior_is_base=False,
                )
                opt_state = _opt_state_to_cpu(opt)

        log.write("log.jsonl", event="grpo_step", step=step, dropped_fallbacks=n_fb,
                  mean_reward=round(sum(mean_rewards) / max(len(mean_rewards), 1), 4),
                  loss=round(loss_val, 4), wddm_vram=sample_wddm_vram(),
                  seconds=round(time.time() - t0, 2), **strength(steer))
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"steer": steer.state(), "opt": opt_state, "step": step}, run_dir / f"steer_grpo_{step:04d}.pt")

    final_gguf = run_dir / "final.gguf"
    mmod.build_gguf(steer, final_gguf)
    log.write("log.jsonl", event="built_final_gguf", path=str(final_gguf), **strength(steer))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        raise
