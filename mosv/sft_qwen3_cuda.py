"""
Native CUDA BF16 SFT trainer for Qwen3-4B MoSV experts on 80-96 GB GPUs
(Colab A100-80GB / G4 RTX PRO 6000 / H100).

Full CUDA optimization stack:
  1. Pure FlashAttention-2 (`F.scaled_dot_product_attention(..., attn_mask=None, is_causal=True, enable_gqa=True)`)
     — ZERO 4D float mask! Right-padding with `labels=-100` is mathematically exact under causal attention
       because real tokens (0..L-1) NEVER attend to right-padding tokens (L..T-1).
  2. Fused C++ `F.rms_norm` replacing Python Qwen3RMSNorm.
  3. Dynamic length-bucketed micro-batching up to `B=8` / `16,384` tokens per micro-batch.
  4. Zero activation checkpointing up to `T <= 14,336` (uses A100's 80 GB HBM2e fully).
  5. Shared frozen prefix (`Layers 0..first_layer-1`) for streaming `KL(p_steered || p_base)` (`--kl-beta 0.05`).
  6. `chunk_size = 2048` streaming LM-head CE + KL backward + disk token cache.
  7. Universal 10-15% MLP envelope (`DOWN_SCALE = 0.06` from `mosv.experts_qwen3`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from mosv.experts_qwen3 import DOWN_SCALE, Steer


def install_flash_cuda_kernels(model) -> None:
    """Install fused C++ F.rms_norm and pure FlashAttention-2 SDPA (is_causal=True, enable_gqa=True, zero 4D mask)."""
    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen3RMSNorm":
            eps = float(mod.variance_epsilon)
            w = mod.weight
            ns = (w.shape[0],)

            def _fast_rms(x, _ns=ns, _w=w, _eps=eps):
                return F.rms_norm(x, _ns, _w, _eps)

            mod.forward = _fast_rms

    for layer in model.model.layers:
        attn = layer.self_attn
        head_dim = int(attn.head_dim)
        scaling = float(attn.scaling)

        def _flash_attn(
            hidden_states,
            position_embeddings,
            attention_mask=None,
            past_key_values=None,
            cache_position=None,
            _a=attn,
            _hd=head_dim,
            _sc=scaling,
            **kw,
        ):
            bsz, q_len, _ = hidden_states.shape
            h_shape = (bsz, q_len, -1, _hd)
            q = _a.q_norm(_a.q_proj(hidden_states).view(h_shape)).transpose(1, 2)
            k = _a.k_norm(_a.k_proj(hidden_states).view(h_shape)).transpose(1, 2)
            v = _a.v_proj(hidden_states).view(h_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=_sc, enable_gqa=True
            )
            out = out.transpose(1, 2).reshape(bsz, q_len, -1)
            return _a.o_proj(out), None

        attn.forward = _flash_attn


def load_or_cache_jsonl(paths: list[Path], tok, max_tokens: int, cache_path: Path) -> list[tuple[torch.Tensor, int]]:
    sig_src = "|".join(f"{p.resolve()}:{p.stat().st_size}:{max_tokens}" for p in paths)
    sig = hashlib.sha1(sig_src.encode()).hexdigest()[:12]
    cfile = cache_path.with_name(f"{cache_path.stem}_{sig}.pt")
    if cfile.exists():
        raw = torch.load(cfile, map_location="cpu", weights_only=False)
        return [
            (x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.long), int(plen))
            for x, plen in raw
        ]

    items: list[tuple[torch.Tensor, int]] = []
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                prompt = str(obj.get("prompt", "")).strip()
                ref = str(obj.get("reference", "")).strip()
                if not prompt or not ref:
                    continue
                p_raw = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                p_ids = list(p_raw["input_ids"]) if hasattr(p_raw, "keys") else list(p_raw)
                r_ids = tok.encode(ref, add_special_tokens=False)
                if tok.eos_token_id is not None:
                    r_ids = r_ids + [tok.eos_token_id]
                full = p_ids + r_ids
                if len(full) > max_tokens:
                    full = full[:max_tokens]
                if len(full) <= len(p_ids) + 4:
                    continue
                items.append((torch.tensor(full, dtype=torch.long), len(p_ids)))
    cfile.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, cfile)
    return items


def build_length_bucketed_steps(
    items: list[tuple[torch.Tensor, int]],
    batch_size: int,
    seed: int,
) -> list[list[int]]:
    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    mega_sz = batch_size * 16
    steps: list[list[int]] = []
    for m0 in range(0, len(order), mega_sz):
        chunk = order[m0 : m0 + mega_sz]
        chunk.sort(key=lambda i: int(items[i][0].numel()), reverse=True)
        for b0 in range(0, len(chunk), batch_size):
            steps.append(chunk[b0 : b0 + batch_size])
    rng.shuffle(steps)
    return steps


def make_micro_batches(
    idxs: list[int],
    items: list[tuple[torch.Tensor, int]],
    max_mb_tokens: int = 28672,
    max_mb_size: int = 8,
) -> list[list[int]]:
    """Pack length-sorted step indices into dynamic micro-batches up to 28k tokens on 80GB A100."""
    ordered = sorted(idxs, key=lambda i: int(items[i][0].numel()), reverse=True)
    mbs: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for i in ordered:
        L = int(items[i][0].numel())
        if L > 14336:
            if cur:
                mbs.append(cur)
                cur, cur_max = [], 0
            mbs.append([i])
            continue
        new_max = max(cur_max, L)
        if cur and (len(cur) >= max_mb_size or new_max * (len(cur) + 1) > max_mb_tokens):
            mbs.append(cur)
            cur, cur_max = [i], L
        else:
            cur.append(i)
            cur_max = new_max
    if cur:
        mbs.append(cur)
    return mbs


def collate_mb(
    mb_idxs: list[int],
    items: list[tuple[torch.Tensor, int]],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast tensor-to-pinned-tensor right-padding (zero Python list->Tensor conversion in training loop)."""
    B = len(mb_idxs)
    max_len = max(int(items[i][0].numel()) for i in mb_idxs)
    if B > 1:
        max_len = ((max_len + 7) // 8) * 8
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, pin_memory=True)
    lbl = torch.full((B, max_len), -100, dtype=torch.long, pin_memory=True)
    for b, idx in enumerate(mb_idxs):
        full_t, plen = items[idx]
        L = int(full_t.numel())
        ids[b, :L].copy_(full_t)
        lbl[b, plen:L].copy_(full_t[plen:L])
    return ids.to(device, non_blocking=True), lbl.to(device, non_blocking=True)


def forward_steered_flash(
    model,
    ids: torch.Tensor,
    first_grad_layer: int,
    steer: Steer,
    need_base: bool,
    ckpt_above: int = 14336,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T = ids.shape
    pos_ids = torch.arange(T, device=ids.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    all_layers = model.model.layers
    n_layers = len(all_layers)

    with torch.no_grad():
        h_pre = model.model.embed_tokens(ids)
        pos_emb = model.model.rotary_emb(h_pre, pos_ids)
        for i in range(first_grad_layer):
            o = all_layers[i](h_pre, position_embeddings=pos_emb, position_ids=pos_ids)
            h_pre = o[0] if isinstance(o, tuple) else o

        h_base = None
        if need_base:
            old_dial = steer.dial
            steer.dial = 0.0
            hb = h_pre
            for i in range(first_grad_layer, n_layers):
                o = all_layers[i](hb, position_embeddings=pos_emb, position_ids=pos_ids)
                hb = o[0] if isinstance(o, tuple) else o
            h_base = model.model.norm(hb)
            steer.dial = old_dial

    h = h_pre.detach().requires_grad_(True)
    use_ckpt = (B * T) > ckpt_above
    for i in range(first_grad_layer, n_layers):
        lyr = all_layers[i]
        if use_ckpt:
            def _run(x, _l=lyr, _pe=pos_emb, _pi=pos_ids):
                o = _l(x, position_embeddings=_pe, position_ids=_pi)
                return o[0] if isinstance(o, tuple) else o
            h = checkpoint(_run, h, use_reentrant=False)
        else:
            o = lyr(h, position_embeddings=pos_emb, position_ids=pos_ids)
            h = o[0] if isinstance(o, tuple) else o
    h_out = model.model.norm(h)
    return h_out, h_base


def streaming_batched_ce_kl_backward(
    hidden: torch.Tensor,
    lm_head_w: torch.Tensor,
    labels: torch.Tensor,
    base_hidden: torch.Tensor | None,
    kl_beta: float,
    chunk_size: int = 2048,
) -> tuple[float, int]:
    """Exact batched CE + optional KL(p_steered || p_base) over valid shifted tokens."""
    B, T, D = hidden.shape
    h_shift = hidden[:, :-1, :].reshape(-1, D)
    y_shift = labels[:, 1:].reshape(-1)
    valid_idx = (y_shift != -100).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return 0.0, 0

    b_shift = base_hidden[:, :-1, :].reshape(-1, D) if (base_hidden is not None and kl_beta > 0.0) else None
    d_h = torch.zeros_like(h_shift)
    ce_total = 0.0

    for s in range(0, n_valid, chunk_size):
        idx = valid_idx[s : s + chunk_size]
        hc = h_shift[idx].detach().requires_grad_(True)
        yc = y_shift[idx]
        logits = F.linear(hc, lm_head_w).float()
        if b_shift is not None:
            # Single log_softmax pass reused for BOTH NLL (CE) and exact reverse-KL (eliminates duplicate 151k-vocab log_softmax!)
            steer_logp = F.log_softmax(logits, dim=-1)
            ce = -steer_logp.gather(1, yc.unsqueeze(1)).sum()
            ce_total += float(ce.detach().item())
            with torch.no_grad():
                base_logp = F.log_softmax(F.linear(b_shift[idx], lm_head_w).float(), dim=-1)
            kl = F.kl_div(base_logp, steer_logp, log_target=True, reduction="sum")
            loss = ce + float(kl_beta) * kl
        else:
            ce = F.cross_entropy(logits, yc, reduction="sum")
            ce_total += float(ce.detach().item())
            loss = ce
        loss.backward()
        d_h[idx] = hc.grad
        del hc, yc, logits, ce, loss

    d_full = torch.zeros_like(hidden)
    d_full[:, :-1, :] = d_h.view(B, T - 1, D)
    hidden.backward(d_full)
    return ce_total, n_valid


def save_ckpt(path: Path, steer: Steer, step: int, epoch: int, best_eval: float, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "classes": list(steer.classes),
            "ff": int(steer.ff),
            "width": int(steer.width),
            "layers": list(steer.layers),
            "gate_cap": float(steer.gate_cap),
            "down_cap": float(steer.down_cap),
            "experts": {l: {k: v.detach().float().cpu() for k, v in parts.items()} for l, parts in steer.experts.items()},
            "gate": {l: g.detach().float().cpu() for l, g in steer.gate.items()},
            "step": step,
            "epoch": epoch,
            "best_eval": best_eval,
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--eval-data", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--layers", type=str, default="14,17,21,29,32,34")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-mb-tokens", type=int, default=28672)
    ap.add_argument("--max-mb-size", type=int, default=8)
    ap.add_argument("--ckpt-above", type=int, default=28672)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--down-scale", type=float, default=DOWN_SCALE)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    vram_tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[cuda-flash-sft] GPU: {gpu_name} ({vram_tot:.1f} GiB) | model={args.base_model}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_tok_cache"

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_items = load_or_cache_jsonl([Path(p) for p in args.data], tok, args.max_tokens, cache_dir / "train.pt")
    eval_items = load_or_cache_jsonl([Path(args.eval_data)], tok, args.max_tokens, cache_dir / "eval.pt") if args.eval_data else []
    tot_tgt = sum(int(full.numel()) - plen for full, plen in train_items)
    print(f"[cuda-flash-sft] loaded {len(train_items):,} train ({tot_tgt/1e6:.2f}M tgt tok), {len(eval_items)} eval in {time.time()-t0:.1f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    install_flash_cuda_kernels(model)

    layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())
    first_layer = min(layers)
    down_cap = float(args.down_scale * math.sqrt(int(model.config.hidden_size)))
    steer = Steer(
        classes=["none", "story"],
        width=int(model.config.hidden_size),
        device=device,
        ff=args.ff,
        layers=layers,
        down_cap=down_cap,
        seed=args.seed,
        force_expert=1,
    )
    steer.attach(model)
    params = steer.parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    steps_per_epoch = math.ceil(len(train_items) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * (step_idx + 1) / max(1, args.warmup_steps)
        prog = (step_idx - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog))))

    def run_eval(step_idx: int) -> float:
        if not eval_items:
            return float("inf")
        ce_sum, tok_sum = 0.0, 0
        with torch.no_grad():
            for idx in range(len(eval_items)):
                ids, lbl = collate_mb([idx], eval_items, tok.pad_token_id, device)
                h, _ = forward_steered_flash(model, ids, first_layer, steer, need_base=False, ckpt_above=10**9)
                h_s = h[:, :-1, :].reshape(-1, h.shape[-1])
                y_s = lbl[:, 1:].reshape(-1)
                v = (y_s != -100).nonzero(as_tuple=False).squeeze(-1)
                for s in range(0, int(v.numel()), args.chunk_size):
                    ci = v[s : s + args.chunk_size]
                    logits = F.linear(h_s[ci], model.lm_head.weight).float()
                    ce_sum += float(F.cross_entropy(logits, y_s[ci], reduction="sum").item())
                tok_sum += int(v.numel())
        val = ce_sum / max(1, tok_sum)
        print(f"[cuda-flash-sft] EVAL step={step_idx:4d} | eval_loss={val:.4f} | ppl={math.exp(min(val, 20)):.2f}", flush=True)
        return val

    start_step = 0
    best_eval = float("inf")
    if args.resume and Path(args.resume).exists():
        rckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        steer.load(rckpt)
        start_step = int(rckpt.get("step", 0))
        best_eval = float(rckpt.get("best_eval", float("inf")))
        print(f"[cuda-flash-sft] resumed from {args.resume} at step={start_step}, best_eval={best_eval:.4f}", flush=True)
    else:
        best_eval = run_eval(0)
    step = start_step
    t_train = time.time()

    for epoch in range(args.epochs):
        step_batches = build_length_bucketed_steps(train_items, args.batch_size, args.seed + epoch)
        for b_idx, batch_idxs in enumerate(step_batches):
            if b_idx < start_step:
                continue
            st0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            mbs = make_micro_batches(batch_idxs, train_items, args.max_mb_tokens, args.max_mb_size)
            loss_sum, tok_sum = 0.0, 0
            for mb in mbs:
                ids, lbl = collate_mb(mb, train_items, tok.pad_token_id, device)
                h, h_base = forward_steered_flash(
                    model, ids, first_layer, steer, need_base=(args.kl_beta > 0.0), ckpt_above=args.ckpt_above
                )
                lv, nt = streaming_batched_ce_kl_backward(h, model.lm_head.weight, lbl, h_base, args.kl_beta, args.chunk_size)
                loss_sum += lv
                tok_sum += nt
                del ids, lbl, h, h_base

            inv_t = 1.0 / max(1, tok_sum)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(inv_t)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            cur_lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.step()
            steer.clamp_norms_()
            step += 1

            dt = time.perf_counter() - st0
            mean_loss = loss_sum * inv_t
            if step <= 5 or step % 15 == 0 or step == total_steps:
                vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                eta_m = (time.time() - t_train) / max(1, step - start_step) * (total_steps - step) / 60.0
                print(
                    f"[cuda-flash-sft] step {step:4d}/{total_steps} | loss={mean_loss:.4f} (ppl={math.exp(min(mean_loss,20)):.2f}) "
                    f"| {tok_sum/max(dt,1e-3):6.0f} tgt tok/s | {dt:.2f}s (mbs={len(mbs)}) | VRAM={vram:.1f} GiB | ETA {eta_m:.1f}m",
                    flush=True,
                )

            if args.eval_every > 0 and step % args.eval_every == 0 and step < total_steps:
                ev = run_eval(step)
                if ev < best_eval:
                    best_eval = ev
                    save_ckpt(out_dir / "steer_sft_best.pt", steer, step, epoch + 1, best_eval, vars(args))

    final_eval = run_eval(step)
    best_eval = min(best_eval, final_eval)
    save_ckpt(out_dir / "steer_sft_final.pt", steer, step, args.epochs, best_eval, vars(args))
    print(f"[cuda-flash-sft] DONE in {(time.time()-t_train)/60:.1f}m | best_eval={best_eval:.4f} | saved {out_dir/'steer_sft_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
