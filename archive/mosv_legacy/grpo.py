"""MoSV v2 GRPO: 2-card rollout pool + live span-weighted comparative judge + clipped GRPO + KL.

Updates only MoSV experts (base transformer stays 100% frozen) using per-token weights derived
from story-level group advantages AND exact good_spans / bad_spans identified by the Judge.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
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
    V6_USAGE,
    DeepSeekOutOfCredit,
    deepseek_balance,
    load_deepseek_direct_key,
    load_deepseek_key,
    local_judge_server,
    sample_wddm_vram,
    score_group_sync,
    score_group_vs_reference,
    span_token_weights,
    zone_span_token_weights,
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


def _start_writer_servers(gguf_path: Path, cards_spec: list[tuple[str, int, int]], slot_ctx: int,
                          kv_type: str = "q4_0", backend: str = "vulkan") -> list:
    """Boot llama-server instances across all cards concurrently rather than waiting card-by-card."""
    if len(cards_spec) <= 1:
        return [llama.start(gguf_path, c, p, slot_ctx, s, kv_type, TARGET.server_flags, backend=backend)
                for c, p, s in cards_spec]
    with ThreadPoolExecutor(max_workers=len(cards_spec)) as boot_pool:
        futs = [boot_pool.submit(llama.start, gguf_path, c, p, slot_ctx, s, kv_type, TARGET.server_flags, backend)
                for c, p, s in cards_spec]
        return [f.result() for f in futs]


def _run_work_stealing_rollouts(
    prompts: list[dict],
    cards_spec: list[tuple[str, int, int]],
    group_size: int,
    max_new: int,
    sampling: str,
    seed_base: int,
    on_group_done=None,
) -> dict[int, list[dict]]:
    """Dynamic work-stealing rollout queue: keeps all GPUs 100% busy and groups each prompt's G drafts on one server for KV prefix reuse."""
    raw_by_prompt: dict[int, list[dict]] = {}
    q: queue.Queue[int] = queue.Queue()
    for p_idx in range(len(prompts)):
        q.put(p_idx)

    total_slots = max(1, sum(s for _, _, s in cards_spec))
    feeders: list[tuple[int, int]] = []
    for _card, port, slots in cards_spec:
        groups_on_card = max(1, slots // max(1, group_size))
        for _ in range(groups_on_card):
            feeders.append((port, max(1, min(group_size, slots))))

    with ThreadPoolExecutor(max_workers=total_slots + len(feeders)) as pool:
        def feeder_loop(port: int) -> None:
            while True:
                try:
                    p_idx = q.get_nowait()
                except queue.Empty:
                    return
                p = prompts[p_idx]
                pid = p.get("id", f"p{p_idx}")
                row_max_new = int(p.get("max_new") or max_new)
                futs = [
                    (g, pool.submit(
                        llama.answer, {"id": pid, "prompt": p["prompt"]}, port, row_max_new,
                        sampling, answers.job_seed(seed_base, pid, "grpo", g), "off", ""
                    ))
                    for g in range(group_size)
                ]
                ordered = [f.result() for _, f in futs]
                raw_by_prompt[p_idx] = ordered
                if on_group_done is not None:
                    on_group_done(p_idx, ordered)

        feeder_futs = [pool.submit(feeder_loop, port) for port, _ in feeders]
        for ff in feeder_futs:
            ff.result()
    return raw_by_prompt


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
    kv_type: str = "q4_0",
    writer_backend: str = "vulkan",
) -> tuple[list[dict], list[list[dict]]]:
    """Generate group_size rollouts per prompt across 1 or 2 GPUs, then judge (live for remote API, sequential zero-overlap for local 35B)."""
    use_local = judge in ("local", "lmstudio")
    scored_by_prompt: dict[int, list[dict]] = {}

    if use_local:
        # Phase 1: 2-GPU work-stealing rollout generation with same-server KV prefix sharing
        t_gen = time.time()
        procs = _start_writer_servers(gguf_path, cards_spec, slot_ctx, kv_type=kv_type, backend=writer_backend)
        try:
            raw_by_prompt = _run_work_stealing_rollouts(prompts, cards_spec, group_size, max_new, sampling, seed_base)
            if log is not None:
                log.write("log.jsonl", event="wave_rollouts_done", wave=wave_tag, seconds=round(time.time() - t_gen, 2),
                          wddm_vram=sample_wddm_vram())
        finally:
            for proc in procs:
                proc.terminate()
            for proc in procs:
                proc.wait()

        # Phase 2: 2-GPU Qwen4-35B-A3B 4-slot comparative judging (16/24 CPU threads feeding 2 GPUs nonstop)
        t_jdg = time.time()
        local_mode = "lmstudio" if judge == "lmstudio" else "rocm"
        local_slots = 1 if local_mode == "lmstudio" else 4
        with local_judge_server(slots=local_slots, mode=local_mode) as judge_url:
            with ThreadPoolExecutor(max_workers=local_slots) as j_pool:
                jfuts = {
                    j_pool.submit(
                        score_group_sync, prompts[p_idx]["prompt"], raw_by_prompt[p_idx],
                        expert, judge_url, "local", seed_base + p_idx, prompts[p_idx],
                    ): p_idx
                    for p_idx in range(len(prompts))
                }
                for jf in as_completed(jfuts):
                    scored_by_prompt[jfuts[jf]] = jf.result()
            if log is not None:
                log.write("log.jsonl", event="wave_judge_done", wave=wave_tag, seconds=round(time.time() - t_jdg, 2),
                          wddm_vram=sample_wddm_vram())
    else:
        use_v6 = expert == "v6_reference"
        if use_v6:
            api_key = load_deepseek_direct_key()
            workers = judge_workers
        else:
            api_key = judge if judge.startswith(("http://", "https://")) else load_deepseek_key()
            workers = 4 if judge.startswith(("http://", "https://")) else judge_workers
        procs = _start_writer_servers(gguf_path, cards_spec, slot_ctx, kv_type=kv_type, backend=writer_backend)
        judge_futs = {}
        t_gen = time.time()
        try:
            with ThreadPoolExecutor(max_workers=workers) as j_pool:
                def submit_judge(p_idx: int, ordered: list[dict]) -> None:
                    if use_v6:
                        jf = j_pool.submit(
                            score_group_vs_reference, prompts[p_idx]["prompt"], ordered, prompts[p_idx]["reference"],
                            prompts[p_idx], api_key, 1200, seed_base + p_idx,
                        )
                    else:
                        jf = j_pool.submit(
                            score_group_sync, prompts[p_idx]["prompt"], ordered, expert, api_key,
                            "deepseek-chat", seed_base + p_idx, prompts[p_idx],
                        )
                    judge_futs[jf] = p_idx

                raw_by_prompt = _run_work_stealing_rollouts(
                    prompts, cards_spec, group_size, max_new, sampling, seed_base, on_group_done=submit_judge
                )
                if log is not None:
                    log.write("log.jsonl", event="wave_rollouts_done", wave=wave_tag, seconds=round(time.time() - t_gen, 2),
                              wddm_vram=sample_wddm_vram())
        finally:
            for proc in procs:
                proc.terminate()
            for proc in procs:
                proc.wait()
        t_jdg = time.time()
        for jf in as_completed(judge_futs):
            scored_by_prompt[judge_futs[jf]] = jf.result()
        if log is not None:
            log.write("log.jsonl", event="wave_judge_done", wave=wave_tag, seconds=round(time.time() - t_jdg, 2),
                      api_usage=dict(V6_USAGE) if use_v6 else None)

    flat_outs = [out for p_idx in range(len(prompts)) for out in raw_by_prompt[p_idx]]
    grouped_scores = [scored_by_prompt[p_idx] for p_idx in range(len(prompts))]
    return flat_outs, grouped_scores


def _append_rollouts(path: Path, step: int, prompts: list[dict], outs: list[dict], grouped_scores: list[list[dict]],
                     group_size: int) -> None:
    """Cache every draft of every wave with its judge result, so samples, benchmarks and later runs never regenerate them.

    The prompt text is not repeated (it lives in the prompt bank); rows carry the prompt id and its metadata."""
    with path.open("a", encoding="utf-8") as f:
        for p_idx, pr in enumerate(prompts):
            for d_idx, (out, sc) in enumerate(zip(outs[p_idx * group_size:(p_idx + 1) * group_size], grouped_scores[p_idx])):
                f.write(json.dumps({
                    "step": step, "prompt_id": pr.get("id"), "draft": d_idx,
                    "stage_role": pr.get("stage_role"), "granularity": pr.get("granularity"),
                    "source_book": pr.get("source_book"),
                    "answer": out.get("answer", ""), "finish": out.get("finish"), "tokens": out.get("tokens"),
                    **{k: v for k, v in sc.items() if k not in ("answer", "prompt")},
                }, ensure_ascii=False) + "\n")


def _encode_reference_items(tok, stop_id: int, rows: list[dict], budget: int, weight: float) -> tuple[list[tuple], list[list[float]]]:
    """(prompt ids, real-author continuation ids) pairs with a constant positive per-token weight.

    Through the clipped surrogate this raises the likelihood of the real text by at most clip_eps per token per pass,
    and the KL term keeps the experts near the base model - a short, gentle SFT on the real books."""
    pair_items, tok_weights = [], []
    for r in rows:
        p_text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok.encode(p_text, add_special_tokens=False)
        a_ids = tok.encode(r["reference"].strip(), add_special_tokens=False) + [stop_id]
        if len(a_ids) >= budget - 768:
            continue
        if len(p_ids) + len(a_ids) > budget:
            keep_tail = budget - len(a_ids) - 256
            p_ids = p_ids[:256] + p_ids[-keep_tail:]
        pair_items.append((p_ids, a_ids))
        tok_weights.append([float(weight)] * len(a_ids))
    return pair_items, tok_weights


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

        z_mode = str(grp_scores[0].get("zone_mode") or "single")
        z_len = len(grp_scores[0].get("zones") or [])
        per_draft_z_advs: list[list[float] | None] = [None] * len(grp_scores)
        has_zone_signal = False
        if z_mode in ("3zone", "4zone_2ch") and z_len >= 2 and all(len(s.get("zones") or []) == z_len for s in grp_scores):
            z_cols = []
            for z_i in range(z_len):
                z_rews = [float(s["zones"][z_i]) - 0.35 * float(s.get("auto_penalty", 0.0)) for s in grp_scores]
                z_cols.append(group_advantages(z_rews))
            per_draft_z_advs = [[z_cols[z_i][d_i] for z_i in range(z_len)] for d_i in range(len(grp_scores))]
            has_zone_signal = any(any(v != 0.0 for v in za) for za in per_draft_z_advs if za)

        if all(a == 0.0 for a in advs) and not has_zone_signal:
            continue
        for out, sc, adv, z_advs in zip(grp_outs, grp_scores, advs, per_draft_z_advs):
            ans = out["answer"]
            if not ans.strip():
                continue
            clean_stop = out.get("finish") == "stop"
            p_text = tok.apply_chat_template([{"role": "user", "content": out["prompt"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
            p_ids = tok.encode(p_text, add_special_tokens=False)
            enc = tok(ans, add_special_tokens=False, return_offsets_mapping=True)
            a_ids = enc["input_ids"] + ([stop_id] if clean_stop else [])
            if not a_ids:
                continue
            # Keep every item inside 1-GPU Flash-Attention SDPA ceiling (12,288 on Qwen3-4B) so 2 GPUs run simultaneous
            # Data-Parallel DDP at 100% utilization instead of falling back to slow two_cards.py CPU ping-pong.
            one_gpu_cap = min(chunk_tokens, 9216 if TARGET.family == "qwen3" else 6144)
            if len(p_ids) + len(a_ids) > one_gpu_cap:
                if len(a_ids) >= one_gpu_cap - 512:
                    continue
                keep_tail = one_gpu_cap - len(a_ids) - 256
                p_ids = p_ids[:256] + p_ids[-keep_tail:]
            offsets = list(enc["offset_mapping"])
            if z_advs is not None:
                w = zone_span_token_weights(ans, offsets, adv, zone_advs=z_advs, zone_mode=z_mode,
                                            good_spans=sc.get("good_spans"), bad_spans=sc.get("bad_spans"))
                end_adv = z_advs[-1]
            else:
                w = span_token_weights(ans, offsets, adv, sc.get("good_spans"), sc.get("bad_spans"))
                end_adv = adv
            if clean_stop:
                # Reinforce <|im_end|> on winning clean stops; never punish it on losing clean stops
                w.append(end_adv * 0.35 if end_adv > 0.0 else 0.0)
            if all(v == 0.0 for v in w):
                continue
            pair_items.append((p_ids, a_ids))
            tok_weights.append(w)
    return pair_items, tok_weights, mean_rewards, dropped_fallbacks


HEAD_SLICE = 512


def _target_logprobs(torch, model, hidden_slice, targets_slice, softcap: float):
    """Fused target log-probability without allocating a second [N, vocab] log_softmax buffer."""
    return -torch.nn.functional.cross_entropy(logits(model, hidden_slice, softcap), targets_slice, reduction="none")


DP_CARD1_MAX_TOKENS = 6656  # display GPU (cuda:1) safe zero-spill chunk budget alongside ~4.3 GiB Windows desktop


def _chunk_cost(pair_items, part: list[int]) -> int:
    return len(part) * max((len(pair_items[i][0]) + len(pair_items[i][1]) for i in part), default=0)


def _compute_one_chunk_lp(torch, model, softcap, pair_items, part, pad_id: int, dev: str):
    batch = build_policy_batch(torch, [pair_items[i][0] for i in part],
                               [pair_items[i][1] for i in part], pad_id, dev)
    attn_mask = None if TARGET.family == "qwen3" else batch["attention_mask"]
    hidden = text_core(model)(input_ids=batch["input_ids"], attention_mask=attn_mask,
                              use_cache=False).last_hidden_state
    sel = hidden[batch["rows"], batch["cols"]].clone()
    del hidden
    lp_parts = []
    for s in range(0, sel.shape[0], HEAD_SLICE):
        e_idx = min(s + HEAD_SLICE, sel.shape[0])
        lp_parts.append(_target_logprobs(torch, model, sel[s:e_idx], batch["targets"][s:e_idx], softcap).cpu())
    del sel, batch
    return torch.cat(lp_parts, dim=0)


def _compute_chunk_logprobs(torch, model, softcap, steer, pair_items, chunks, pad_id: int = 0,
                            dial_override: float | None = None) -> list:
    """Compute per-token logprobs across chunks on cuda:0."""
    saved_dial = getattr(steer, "dial", 1.0)
    if dial_override is not None and hasattr(steer, "dial"):
        steer.dial = float(dial_override)
    out = []
    try:
        with torch.no_grad():
            for part in chunks:
                out.append(_compute_one_chunk_lp(torch, model, softcap, pair_items, part, pad_id, "cuda:0"))
    finally:
        if dial_override is not None and hasattr(steer, "dial"):
            steer.dial = saved_dial
    return out


def _run_clipped_epochs(torch, model, softcap, steer, opt, pair_items, tok_weights, chunks, epochs, clip_eps, kl_beta,
                        pad_id: int = 0, log=None, event_prefix="pool_epoch", grad_accum_chunks: int = 4,
                        behavior_is_base: bool = True):
    """Run minibatch clipped GRPO + reverse-KL on cuda:0."""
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
                del hidden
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
    """Run clipped GRPO epochs in an isolated 1-GPU ROCm OS process so process exit frees 100% of rocBLAS VRAM."""
    import pickle

    job = pickle.loads(job_path.read_bytes())
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = str(job["torch_hip"])
    import torch

    torch.set_num_threads(min(10, max(4, (os.cpu_count() or 16) // 2)))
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

    log = Log(Path(job["run_dir"])) if job.get("write_log", True) else None
    loss_val = _run_clipped_epochs(
        torch, model, softcap, steer, opt, job["pair_items"], job["tok_weights"], job["chunks"],
        job["epochs"], job["clip_eps"], job["kl_beta"], pad_id=job["pad_id"], log=log,
        event_prefix=job["event_prefix"], grad_accum_chunks=job["grad_accum_chunks"],
        behavior_is_base=job["behavior_is_base"],
    )
    out = {"steer": steer.state(), "opt": _opt_state_to_cpu(opt), "loss": float(loss_val)}
    torch.save(out, job_path)


def _merge_two_worker_results(torch, steer, res0: dict, res1: dict, w0: float, w1: float) -> tuple[dict, float]:
    """Weighted merge of two simultaneous OS-isolated Data-Parallel GPU worker checkpoints + AdamW states."""
    st0, st1 = res0["steer"], res1["steer"]
    merged_st = dict(st0)
    merged_exps = {}
    for layer, e0 in st0["experts"].items():
        e1 = st1["experts"][layer]
        merged_exps[layer] = {k: (e0[k].float() * w0 + e1[k].float() * w1).to(e0[k].dtype) for k in e0}
    merged_st["experts"] = merged_exps
    steer.load(merged_st)
    if hasattr(steer, "clamp_norms_"):
        steer.clamp_norms_()

    opt0, opt1 = res0["opt"], res1["opt"]
    merged_opt = {"param_groups": opt0["param_groups"], "state": {}}
    for pid, s0 in opt0.get("state", {}).items():
        s1 = opt1.get("state", {}).get(pid)
        if not s1:
            merged_opt["state"][pid] = s0
            continue
        ms = {}
        for k, v0 in s0.items():
            v1 = s1.get(k, v0)
            if k == "step":
                ms[k] = v0 if (not hasattr(v0, "item") or float(v0) >= float(v1)) else v1
            elif hasattr(v0, "float") and v0.is_floating_point():
                ms[k] = (v0.float() * w0 + v1.float() * w1).to(v0.dtype)
            else:
                ms[k] = v0
        merged_opt["state"][pid] = ms
    return merged_opt, float(res0["loss"]) * w0 + float(res1["loss"]) * w1


def _dispatch_gpu_worker(run_dir: Path, args, steer, opt_state, pair_items, tok_weights, chunks,
                         epochs: int, pad_id: int, event_prefix: str, grad_accum_chunks: int,
                         behavior_is_base: bool) -> tuple[dict, float]:
    import pickle
    import torch

    small_c = [c for c in chunks if _chunk_cost(pair_items, c) <= DP_CARD1_MAX_TOKENS]
    big_c = [c for c in chunks if _chunk_cost(pair_items, c) > DP_CARD1_MAX_TOKENS]
    use_two_procs = (
        args.cards == 2 and TARGET.family == "qwen3" and len(chunks) >= 6 and len(small_c) >= 2
    )

    clean_env = dict(os.environ)
    clean_env.pop("PYTORCH_HIP_ALLOC_CONF", None)
    clean_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    if use_two_procs:
        # Balance quadratic attention compute (~44% on display HIP 1 <=6656 tok, ~56% on headless HIP 0 <=9216 tok)
        # so both OS processes stay saturated and finish at virtually the same second.
        def q_weight(c):
            return max(1.0, float(_chunk_cost(pair_items, c))) ** 1.25

        total_qw = sum(q_weight(c) for c in chunks)
        target_c1_qw = 0.44 * total_qw
        small_sorted = sorted(small_c, key=q_weight, reverse=True)
        c1_chunks, c0_extra, acc_qw = [], [], 0.0
        for c in small_sorted:
            cw = q_weight(c)
            if (acc_qw + cw <= target_c1_qw or not c1_chunks) and (len(big_c) + len(c0_extra) + (len(small_sorted) - len(c1_chunks) - 1) >= 1):
                c1_chunks.append(c)
                acc_qw += cw
            else:
                c0_extra.append(c)
        c0_chunks = big_c + c0_extra
        if c0_chunks and c1_chunks:
            def pack_shard(sub_chunks):
                used_old = sorted({i for part in sub_chunks for i in part})
                remap = {old_i: new_i for new_i, old_i in enumerate(used_old)}
                sub_pairs = [pair_items[i] for i in used_old]
                sub_tw = [tok_weights[i] for i in used_old]
                sub_c = [[remap[i] for i in part] for part in sub_chunks]
                return sub_pairs, sub_tw, sub_c, len(used_old)

            p0_items, tw0, ch0, n0 = pack_shard(c0_chunks)
            p1_items, tw1, ch1, n1 = pack_shard(c1_chunks)
            j0_p = run_dir / "_gpu_worker_job0.bin"
            j1_p = run_dir / "_gpu_worker_job1.bin"
            common = {
                "run_dir": str(run_dir), "seed": args.seed, "lr": args.lr, "w2_lr": args.w2_lr,
                "weight_decay": args.weight_decay, "steer": steer.state(), "opt": opt_state,
                "epochs": epochs, "clip_eps": args.clip_eps, "kl_beta": args.kl_beta,
                "pad_id": pad_id, "behavior_is_base": behavior_is_base, "router_jitter": args.router_jitter,
            }
            j0_p.write_bytes(pickle.dumps({
                **common, "torch_hip": "0", "memory_share": max(0.92, args.memory_share),
                "pair_items": p0_items, "tok_weights": tw0, "chunks": ch0,
                "event_prefix": event_prefix, "grad_accum_chunks": max(1, min(grad_accum_chunks, len(ch0) // 2 or 1)),
                "write_log": True,
            }))
            j1_p.write_bytes(pickle.dumps({
                **common, "torch_hip": "1", "memory_share": 0.72,
                "pair_items": p1_items, "tok_weights": tw1, "chunks": ch1,
                "event_prefix": f"{event_prefix}_card1", "grad_accum_chunks": max(1, min(grad_accum_chunks, len(ch1) // 2 or 1)),
                "write_log": False,
            }))
            env0 = {**clean_env, "MOSV_MODEL": TARGET.name, "HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
            env1 = {**clean_env, "MOSV_MODEL": TARGET.name, "HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "1"}
            proc0 = subprocess.Popen([sys.executable, "-m", "mosv.grpo", "--_gpu-worker", str(j0_p)], env=env0)
            proc1 = subprocess.Popen([sys.executable, "-m", "mosv.grpo", "--_gpu-worker", str(j1_p)], env=env1)
            rc0, rc1 = proc0.wait(), proc1.wait()
            if rc0 != 0 or rc1 != 0:
                raise subprocess.CalledProcessError(rc0 or rc1, "2-process _gpu-worker")
            res0 = torch.load(j0_p, map_location="cpu", weights_only=False)
            res1 = torch.load(j1_p, map_location="cpu", weights_only=False)
            j0_p.unlink(missing_ok=True)
            j1_p.unlink(missing_ok=True)
            w0 = n0 / max(1, n0 + n1)
            return _merge_two_worker_results(torch, steer, res0, res1, w0, 1.0 - w0)

    job_path = run_dir / "_gpu_worker_job.bin"
    job = {
        "run_dir": str(run_dir),
        "torch_hip": args.torch_hip,
        "memory_share": max(0.92, args.memory_share),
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
        "write_log": True,
    }
    job_path.write_bytes(pickle.dumps(job))
    env = {**clean_env, "MOSV_MODEL": TARGET.name, "HIP_VISIBLE_DEVICES": str(args.torch_hip),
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
    p.add_argument("--expert", default="general", help="craft rubric: general | v5_reader | prose | narrative | character_dialogue | world_continuity")
    p.add_argument("--ff", type=int, default=128, help="MoSV expert hidden dimension when starting fresh (128 default, 256 for v5)")
    p.add_argument("--stage2-prompts", type=Path, default=None, help="optional Stage-2 full/multi-chapter prompt bank switched in at --stage2-start-step")
    p.add_argument("--stage2-start-step", type=int, default=13, help="1-indexed online step at which --stage2-prompts becomes active")
    p.add_argument("--stage2-prompts-per-step", type=int, default=10, help="prompts per wave once --stage2-prompts is active")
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
    p.add_argument("--start-step", type=int, default=1, help="1-indexed starting online wave (use when resuming mid-run from --checkpoint)")
    p.add_argument("--steps", type=int, default=0, help="online GRPO waves (all clipped + KL)")
    p.add_argument("--cards", type=int, default=2, choices=[1, 2], help="1 or 2 GPUs for Phase A base pool")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--w2-lr", type=float, default=1e-3)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--chunk-tokens", type=int, default=4096)
    p.add_argument("--max-new", type=int, default=1200)
    p.add_argument("--slot-ctx", type=int, default=0, help="per-slot llama.cpp context (0 = auto: 20480 if chunk_tokens>=8192 else max_new+768)")
    p.add_argument("--kv-type", default="q4_0", choices=["q4_0", "q8_0", "f16"], help="KV cache quantization for writer rollout servers")
    p.add_argument("--writer-backend", default="auto", choices=["auto", "rocm", "vulkan"], help="writer llama-server backend (auto prefers ROCm 2.86.1)")
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--memory-share", type=float, default=MEMORY_SHARE)
    p.add_argument("--torch-hip", default="0", help="PyTorch HIP device index (0 = headless RX 9070 XT)")
    p.add_argument("--writer-card", default="Vulkan0", help="llama.cpp device for online waves when sharing with PyTorch")
    p.add_argument("--writer-port", type=int, default=8111)
    p.add_argument("--judge", default="deepseek", help="deepseek | local (2-GPU Qwen4-35B-A3B ROCm) | lmstudio | http://...")
    p.add_argument("--router-top-k", type=int, default=0, help="active MoE slots per token (0 = auto: 2 for >=3 classes, 1 for 2 classes)")
    p.add_argument("--router-jitter", type=float, default=0.08, help="Phase A router logit Gaussian jitter (relative to logit std) to immunize experts")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup-ref", type=int, default=0, help="v6: study N real-author continuations before practice (0 = off)")
    p.add_argument("--warmup-weight", type=float, default=0.5, help="v6: per-token weight of the warm-up (clipped like GRPO)")
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--min-api-balance", type=float, default=0.10,
                   help="v6: stop and save (final.gguf) before a wave when the DeepSeek balance drops below this many USD")
    p.add_argument("--reset-opt", action="store_true",
                   help="when resuming from --checkpoint, start with a fresh AdamW optimizer (drops old momentum)")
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
    stage2_rows = read_rows(args.stage2_prompts) if args.stage2_prompts else []

    need(TARGET.hf, TARGET.base_gguf)
    sampling = json.dumps({**recommended_sampling(TARGET.hf), "temperature": 0.85})
    rng = random.Random(args.seed)

    writer_backend = ("rocm" if llama.ROCM_SERVER.exists() else "vulkan") if args.writer_backend == "auto" else args.writer_backend
    pool_data = None
    slot_ctx = args.slot_ctx if args.slot_ctx > 0 else (
        20480 if (args.chunk_tokens >= 8192 or stage2_rows) else max(2048, args.max_new + 768)
    )
    if writer_backend == "rocm":
        # ROCm0 = headless 16 GB, ROCm1 = display 16 GB; measured 2026-12-09: (8, 4) at 20,480 q4_0 = 273.8 tok/s, 0 spill
        rocm_caps = ((8, 4) if TARGET.family == "qwen3" else (4, 2)) if slot_ctx >= 12288 else ((24, 8) if TARGET.family == "qwen3" else (6, 4))
        two_card_spec = [(c, p, cap) for (c, p), cap in zip(llama.ROCM_CARDS[:args.cards], rocm_caps[:args.cards])]
    else:
        slot_caps = ((4, 8) if TARGET.family == "qwen3" else (2, 4)) if slot_ctx >= 12288 else (6, 28)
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
            two_card_spec, slot_ctx=slot_ctx, judge=args.judge, kv_type=args.kv_type, writer_backend=writer_backend,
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

    use_isolated_worker = args.judge in ("local", "lmstudio") or args.expert == "v6_reference"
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
        opt_state = None if args.reset_opt else saved.get("opt")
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
        steer = make_steer(classes, width, steer_dev, ff=args.ff, seed=args.seed)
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

    effective_chunk_budget = min(args.chunk_tokens, 9216 if TARGET.family == "qwen3" else 6144)
    if pool_data is not None:
        pool_prompts, pool_outs, pool_scores = pool_data
        pair_items, tok_weights, _, n_fb = _encode_scored_groups(
            tok, stop_id, pool_prompts, pool_outs, pool_scores, args.group_size, effective_chunk_budget
        )
        if n_fb:
            log.write("log.jsonl", event="pool_judge_fallbacks_dropped", groups=n_fb)
        if pair_items:
            lengths = [len(p) + len(a) for p, a in pair_items]
            chunks = token_chunks(list(range(len(pair_items))), lengths, effective_chunk_budget)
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

    if args.warmup_ref > 0 and not (run_dir / "steer_grpo_warmup.pt").exists():
        # v6 warm-up: study the real authors' continuations before practice (clipped, KL-anchored -> a gentle SFT).
        t_w = time.time()
        ref_pool = [r for r in rows + stage2_rows if r.get("reference")]
        w_rows = _sample_stratified(ref_pool, min(args.warmup_ref, len(ref_pool)), random.Random(args.seed + 7))
        pair_items, tok_weights = _encode_reference_items(tok, stop_id, w_rows, effective_chunk_budget, args.warmup_weight)
        lengths = [len(p) + len(a) for p, a in pair_items]
        chunks = token_chunks(list(range(len(pair_items))), lengths, effective_chunk_budget)
        log.write("log.jsonl", event="warmup_start", examples=len(pair_items), chunks=len(chunks),
                  answer_tokens=sum(len(a) for _, a in pair_items))
        opt_state, w_loss = _dispatch_gpu_worker(
            run_dir, args, steer, opt_state, pair_items, tok_weights, chunks,
            args.warmup_epochs, pad_id, "warmup_epoch", args.grad_accum_chunks, False,
        )
        torch.save({"steer": steer.state(), "opt": opt_state, "step": 0}, run_dir / "steer_grpo_warmup.pt")
        mmod.build_gguf(steer, run_dir / "milestone_warmup.gguf")
        log.write("log.jsonl", event="warmup_done", loss=round(w_loss, 4), seconds=round(time.time() - t_w, 2),
                  wddm_vram=sample_wddm_vram(), **strength(steer))

    step_gguf = run_dir / "rollout_current.gguf"
    online_slots = min(14, TARGET.slots[0]) if TARGET.slots else 14
    for skipped_step in range(1, max(1, args.start_step)):
        sk_stage2 = bool(stage2_rows) and skipped_step >= args.stage2_start_step
        _sample_stratified(stage2_rows if sk_stage2 else rows,
                           args.stage2_prompts_per_step if sk_stage2 else args.prompts_per_step, rng)

    for step in range(max(1, args.start_step), args.steps + 1):
        t0 = time.time()
        in_stage2 = bool(stage2_rows) and step >= args.stage2_start_step
        active_pool = stage2_rows if in_stage2 else rows
        n_pick = args.stage2_prompts_per_step if in_stage2 else args.prompts_per_step
        batch_prompts = _sample_stratified(active_pool, n_pick, rng)
        if args.expert == "v6_reference":
            bal = deepseek_balance()
            if bal is not None and bal < args.min_api_balance:
                log.write("log.jsonl", event="stopped_out_of_api_credit", step=step, balance_usd=bal,
                          last_saved=f"steer_grpo_{step - 1:04d}.pt")
                break
        mmod.build_gguf(steer, step_gguf, patch_inplace=True)
        wave_cards = two_card_spec if use_isolated_worker else [(args.writer_card, args.writer_port, online_slots)]
        try:
            outs, grouped_scores = _generate_and_judge_wave(
                batch_prompts, step_gguf, args.expert, args.group_size, args.max_new, sampling, args.seed + step,
                wave_cards, slot_ctx=slot_ctx, judge=args.judge, log=log, wave_tag=f"step_{step}",
                kv_type=args.kv_type, writer_backend=writer_backend,
            )
        except DeepSeekOutOfCredit:
            # Drafts of this wave cannot be graded: keep everything learned so far and stop cleanly.
            log.write("log.jsonl", event="stopped_out_of_api_credit", step=step, balance_usd=deepseek_balance(),
                      last_saved=f"steer_grpo_{step - 1:04d}.pt")
            break
        _append_rollouts(run_dir / "rollouts.jsonl", step, batch_prompts, outs, grouped_scores, args.group_size)
        pair_items, tok_weights, mean_rewards, n_fb = _encode_scored_groups(
            tok, stop_id, batch_prompts, outs, grouped_scores, args.group_size, effective_chunk_budget
        )
        loss_val = 0.0
        if pair_items:
            lengths = [len(p) + len(a) for p, a in pair_items]
            chunks = token_chunks(list(range(len(pair_items))), lengths, effective_chunk_budget)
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
        if stage2_rows and step == args.stage2_start_step - 1:
            mmod.build_gguf(steer, run_dir / "milestone_stage1.gguf")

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
