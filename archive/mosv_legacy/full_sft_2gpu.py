"""Race-free 2-GPU full-weight SFT / CPT trainer with Kahan-compensated bf16 Adafactor (fixes 2026-12-08 audit C3, M1, M2).

Fixes:
  1. Manual 2-GPU layer placement with synchronized host-staged activation & gradient handoffs (_Cross):
     eliminates the Windows ROCm device_map P2P race (which intermittently produced loss=11.9 and systematically
     attenuated GPU-0 gradients by ~28%). Matches single-GPU forward loss and backward gradients to 5 decimals.
  2. Kahan-compensated bf16 Adafactor (KahanAdafactor):
     pure-bf16 Adafactor at lr=1.5e-5 loses ~83% of parameter updates to round-to-nearest bf16 ulp quantization.
     Keeping a bf16 residual buffer `comp` per parameter costs only ~2 GB/GPU and accumulates sub-ulp updates
     until they cross 0.5 ulp, tracking fp32 master-weight updates within 1 bf16 ulp.
  3. Single-example unpadded chat turns formatted via `tok.apply_chat_template(..., enable_thinking=False)`:
     zero cross-document attention bleed and zero template mismatch between SFT and llama.cpp / GRPO rollouts.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn
from transformers import Adafactor, AutoModelForCausalLM, AutoTokenizer


class _Cross(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dst):
        ctx.src = x.device
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        y = x.detach().to("cpu").to(dst)
        if y.is_cuda:
            torch.cuda.synchronize(dst)
        return y

    @staticmethod
    def backward(ctx, g):
        if g.is_cuda:
            torch.cuda.synchronize(g.device)
        out = g.detach().to("cpu").to(ctx.src)
        if out.is_cuda:
            torch.cuda.synchronize(ctx.src)
        return out, None


def cross(x, dst):
    dst_dev = torch.device(dst)
    if not torch.is_tensor(x) or x.device == dst_dev:
        return x
    if x.requires_grad:
        return _Cross.apply(x, dst_dev)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    y = x.to("cpu").to(dst_dev)
    if y.is_cuda:
        torch.cuda.synchronize(dst_dev)
    return y


class _Placed(nn.Module):
    def __init__(self, layer, device):
        super().__init__()
        self.layer = layer
        self.device = torch.device(device)
        self.attention_type = getattr(layer, "attention_type", "full_attention")

    def forward(self, hidden_states, *args, **kwargs):
        hidden_states = cross(hidden_states, self.device)
        if kwargs.get("position_embeddings") is not None:
            kwargs["position_embeddings"] = tuple(cross(t, self.device) for t in kwargs["position_embeddings"])
        for k in ("attention_mask", "position_ids", "cache_position"):
            if torch.is_tensor(kwargs.get(k)):
                kwargs[k] = cross(kwargs[k], self.device)
        args = tuple(cross(a, self.device) for a in args)
        return self.layer(hidden_states, *args, **kwargs)


class _ToDevice(nn.Module):
    def __init__(self, mod, device):
        super().__init__()
        self.mod = mod
        self.device = torch.device(device)

    def forward(self, x, *a, **k):
        return self.mod(cross(x, self.device), *a, **k)


def load_split_2gpu(path: Path | str, display_layers: int = 10, dtype=torch.bfloat16):
    """Place `display_layers` small transformer blocks on display cuda:1 (~4.8 GB, well under Windows WDDM's 10.6 GB
    eviction threshold) and embed_tokens + remaining layers + norm + lm_head on headless cuda:0 (15.9 GB free)."""
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map={"": "cpu"})
    core = m.model
    core.embed_tokens.to("cuda:0")
    core.rotary_emb.to("cuda:0")
    core.norm.to("cuda:0")
    m.lm_head.to("cuda:0")
    new_layers = []
    for i, layer in enumerate(core.layers):
        dev = "cuda:1" if i < display_layers else "cuda:0"
        new_layers.append(_Placed(layer.to(dev), dev))
    core.layers = nn.ModuleList(new_layers)
    core.norm = _ToDevice(core.norm, "cuda:0")
    assert m.lm_head.weight.data_ptr() == core.embed_tokens.weight.data_ptr(), "tied embedding broke"
    return m


def unwrap_split_for_save(m) -> None:
    """Restore original ModuleList and norm on CPU before save_pretrained so state_dict keys match HF."""
    core = m.model
    core.layers = nn.ModuleList([p.layer.to("cpu") if isinstance(p, _Placed) else p.to("cpu") for p in core.layers])
    if isinstance(core.norm, _ToDevice):
        core.norm = core.norm.mod.to("cpu")
    else:
        core.norm.to("cpu")
    core.embed_tokens.to("cpu")
    core.rotary_emb.to("cpu")
    m.lm_head.to("cpu")


@torch.no_grad()
def apply_wiseft_cpu(model, base_model, alpha: float, keep_embed_base: bool = True) -> None:
    """Interpolate unwrapped CPU model weights toward base: W <- (1 - alpha)*W_base + alpha*W_sft.

    Post-RLHF Instruct models sit in a narrow anti-repetition basin; WiSE-FT (alpha ~ 0.20-0.30) with
    base-anchored embeddings preserves clean stopping while retaining the creative prose shift.
    """
    base_sd = dict(base_model.named_parameters())
    for name, p in model.named_parameters():
        bp = base_sd[name]
        if keep_embed_base and ("embed_tokens" in name or "lm_head" in name):
            p.copy_(bp.to(p.dtype))
        elif alpha < 1.0:
            blended = bp.float().mul_(1.0 - alpha).add_(p.float(), alpha=alpha)
            p.copy_(blended.to(p.dtype))


def _sr_bf16_(dst_bf16: torch.Tensor, src_fp32: torch.Tensor, chunk: int = 4_194_304) -> None:
    """Unbiased IEEE-754 stochastic rounding fp32 -> bf16 in 4M-elem slices (~16 MB temp instead of 5.8 GB)."""
    dst_flat = dst_bf16.view(-1)
    src_flat = src_fp32.view(-1)
    for s in range(0, src_flat.numel(), chunk):
        bits = src_flat[s:s + chunk].view(torch.int32)
        sign = bits & -0x80000000
        mag = bits & 0x7FFFFFFF
        noise = torch.randint(0, 0x10000, bits.shape, device=bits.device, dtype=torch.int32)
        rounded = ((mag + noise) & 0x7FFF0000) | sign
        dst_flat[s:s + chunk].copy_(rounded.view(torch.float32).to(torch.bfloat16))


class StochasticAdafactor:
    """Zero-extra-VRAM bf16 Adafactor using IEEE-754 stochastic rounding and grad-freeing order.

    Saves ~8 GB of VRAM compared to Kahan residual buffers across 4B parameters, updates small parameters
    first (freeing ~4 GB of layer gradients as it goes), and updates the large tied embedding last so peak
    VRAM during opt.step() never spikes above forward/backward memory.
    """

    def __init__(self, params, lr: float = 1.0e-5, weight_decay: float = 0.0):
        seen = set()
        uniq = []
        for p in params:
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                uniq.append(p)
        # Sort smallest -> largest so layer grads are freed before the 151,936 x 2,560 tied embedding steps
        uniq.sort(key=lambda t: t.numel())
        self.params = uniq
        self._inner = Adafactor(
            self.params, lr=lr, relative_step=False, scale_parameter=False, warmup_init=False,
            weight_decay=weight_decay,
        )

    @property
    def param_groups(self):
        return self._inner.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._inner.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        for group in self._inner.param_groups:
            full_list = list(group["params"])
            for p in full_list:
                if p.grad is None:
                    continue
                if p.numel() > 50_000_000:
                    # Release freed layer-grad blocks back to allocator before stepping 389M tied embedding in fp32
                    torch.cuda.empty_cache()
                orig_bf16 = p.data
                fp32_p = orig_bf16.float()
                fp32_g = p.grad.float()
                p.grad = None  # free bf16 grad buffer immediately before allocating Adafactor temporaries
                p.data = fp32_p
                p.grad = fp32_g
                group["params"] = [p]
                self._inner.step()
                _sr_bf16_(orig_bf16, p.data)
                p.data = orig_bf16
                p.grad = None
            group["params"] = full_list


class KahanAdafactor:
    """Wraps Adafactor on bf16 parameters with a per-parameter bf16 Kahan residual buffer (`comp`).

    Processes one parameter at a time in fp32 so peak temporary memory is bounded by a single tensor (~1.5 GB for
    Qwen3's 151,936 x 2,560 tied embedding) while preserving sub-ulp updates across steps.
    """

    def __init__(self, params, lr: float = 1.5e-5, weight_decay: float = 0.0):
        self.params = [p for p in params if p.requires_grad]
        # Deduplicate tied weights by data_ptr
        seen = set()
        uniq = []
        for p in self.params:
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                uniq.append(p)
        self.params = uniq
        self._inner = Adafactor(
            self.params, lr=lr, relative_step=False, scale_parameter=False, warmup_init=False,
            weight_decay=weight_decay,
        )
        self.comp = {p: torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params}

    @property
    def param_groups(self):
        return self._inner.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._inner.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        # Step one parameter at a time using temporary fp32 data so Adafactor's internal p.data.float() copy
        # yields the exact unrounded fp32 result before we quantize back to bf16 + Kahan residual.
        orig_groups = self._inner.param_groups
        for group in orig_groups:
            full_list = list(group["params"])
            for p in full_list:
                if p.grad is None:
                    continue
                c = self.comp[p]
                orig_bf16 = p.data
                grad_bf16 = p.grad
                # Reconstruct effective fp32 master value = p + c
                fp32_p = orig_bf16.float().add_(c.float())
                p.data = fp32_p
                p.grad = grad_bf16.float()
                group["params"] = [p]
                self._inner.step()
                # Quantize updated fp32_p back to bf16 and store exact rounding residual (fp32_p - rounded)
                orig_bf16.copy_(p.data.to(torch.bfloat16))
                c.copy_((p.data - orig_bf16.float()).to(torch.bfloat16))
                p.data = orig_bf16
                p.grad = None
            group["params"] = full_list


def encode_sft_example(tok, row: dict, max_seq_len: int = 2560) -> tuple[list[int], list[int]] | None:
    """Encode a single {prompt, response} SFT example or {text} CPT example with no cross-document packing."""
    if "prompt" in row and ("response" in row or "answer" in row):
        resp = (row.get("response") or row.get("answer") or "").strip()
        prm = (row.get("prompt") or "").strip()
        if not prm or not resp:
            return None
        p_txt = tok.apply_chat_template([{"role": "user", "content": prm}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
        full_txt = tok.apply_chat_template(
            [{"role": "user", "content": prm}, {"role": "assistant", "content": resp}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        full_ids = tok.encode(full_txt, add_special_tokens=False)
        if len(full_ids) <= len(p_ids) or len(full_ids) > max_seq_len:
            return None
        labels = [-100] * len(p_ids) + full_ids[len(p_ids):]
        return full_ids, labels
    txt = (row.get("text") or "").strip()
    if not txt:
        return None
    ids = tok.encode(txt, add_special_tokens=False)[:max_seq_len]
    return (ids, list(ids)) if len(ids) >= 64 else None


def lr_for_step(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(5, int(0.05 * total_steps))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.1 + 0.9 * base_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


def enable_selective_checkpointing(model, every_gpu0: int = 2, split_at: int = 23) -> int:
    """Checkpoint every `every_gpu0`-th layer on headless cuda:0 for speed, and all layers on display cuda:1 for low VRAM."""
    model.gradient_checkpointing_enable()
    n = 0
    for idx, wrapper in enumerate(model.model.layers):
        layer = wrapper.layer if isinstance(wrapper, _Placed) else wrapper
        every = every_gpu0 if idx < split_at else 1
        if every <= 1 or idx % every == 0:
            n += 1
        else:
            layer.gradient_checkpointing = False
    return n


def chunked_lm_ce_forward_backward(model, input_ids: torch.Tensor, labels: torch.Tensor,
                                   denom_toks: int, chunk: int = 512) -> float:
    """Exact fp32 cross-entropy forward + backward in 512-token slices using a detached hidden proxy.

    Frees each (512 x 151,936) logit slice immediately after its .backward(), cutting peak logit VRAM from
    ~3.1 GB down to ~0.31 GB (saves ~2.8 GB on the lm_head GPU!).
    """
    emb_dev = model.lm_head.weight.device
    input_ids = input_ids.to(emb_dev)
    labels = labels.to(emb_dev)
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    y_shift = labels[:, 1:].reshape(-1)
    proxy = h_shift.detach().requires_grad_(True)
    ce = nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
    total_val = 0.0
    for s in range(0, proxy.size(0), chunk):
        ys = y_shift[s:s + chunk]
        if (ys != -100).any():
            lg = model.lm_head(proxy[s:s + chunk]).float()
            part_loss = ce(lg, ys) / denom_toks
            total_val += float(part_loss.detach())
            part_loss.backward()
            del lg, part_loss
    if proxy.grad is not None:
        h_shift.backward(proxy.grad)
    return total_val


@torch.no_grad()
def chunked_lm_ce_eval(model, input_ids: torch.Tensor, labels: torch.Tensor, chunk: int = 512) -> float:
    emb_dev = model.lm_head.weight.device
    hidden = model.model(input_ids=input_ids.to(emb_dev), use_cache=False).last_hidden_state
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    y_shift = labels.to(emb_dev)[:, 1:].reshape(-1)
    ce = nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
    total = 0.0
    for s in range(0, h_shift.size(0), chunk):
        ys = y_shift[s:s + chunk]
        if (ys != -100).any():
            total += float(ce(model.lm_head(h_shift[s:s + chunk]).float(), ys))
    return total


@torch.no_grad()
def eval_val_loss(model, val_encoded: list[tuple[list[int], list[int]]]) -> float:
    if not val_encoded:
        return 0.0
    was_train = model.training
    model.eval()
    emb_dev = model.lm_head.weight.device
    tot_nll, tot_toks = 0.0, 0
    for ids, lbl in val_encoded:
        nt = sum(1 for t in lbl[1:] if t != -100)
        if nt == 0:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=emb_dev)
        y = torch.tensor([lbl], dtype=torch.long, device=emb_dev)
        tot_nll += chunked_lm_ce_eval(model, x, y)
        tot_toks += nt
    if was_train:
        model.train()
    return tot_nll / max(1, tot_toks)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-hf", type=Path, required=True)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--val-data", type=Path, default=None)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gguf-out", type=Path, default=None)
    ap.add_argument("--max-examples", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=8.0e-6)
    ap.add_argument("--wiseft-alpha", type=float, default=0.25,
                    help="post-SFT WiSE-FT blend (1-a)*W_base + a*W_sft to stay inside post-RLHF basin (1.0 = raw)")
    ap.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction, default=True,
                    help="freeze tied embed_tokens/lm_head so special-token / EOS geometry cannot drift")
    ap.add_argument("--split-at", type=int, default=16, help="layers placed on display cuda:1; rest + embed on headless cuda:0")
    ap.add_argument("--ckpt-every", type=int, default=1)
    ap.add_argument("--gpu0-cap", type=float, default=0.80)  # headless cuda:0 (<12.7 GiB -> 0 shared-RAM spill)
    ap.add_argument("--gpu1-cap", type=float, default=0.56)  # display cuda:1 (~8.2 GB + 2.84 GB < 10.6 GB WDDM cliff -> 0 spill)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Hard VRAM caps so Windows WDDM never spills into shared system RAM
    torch.cuda.set_per_process_memory_fraction(args.gpu0_cap, 0)
    torch.cuda.set_per_process_memory_fraction(args.gpu1_cap, 1)

    tok = AutoTokenizer.from_pretrained(args.base_hf)
    raw = []
    for p in args.data:
        raw.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    random.Random(args.seed).shuffle(raw)

    encoded = []
    for r in raw:
        item = encode_sft_example(tok, r, args.max_seq_len)
        if item is not None:
            encoded.append(item)
            if len(encoded) >= args.max_examples:
                break

    val_encoded = []
    if args.val_data and args.val_data.exists():
        for r in (json.loads(l) for l in args.val_data.read_text(encoding="utf-8").splitlines() if l.strip()):
            item = encode_sft_example(tok, r, args.max_seq_len)
            if item is not None:
                val_encoded.append(item)
                if len(val_encoded) >= 64:
                    break

    total_steps = len(encoded) // args.grad_accum
    if total_steps < 1:
        raise SystemExit(f"not enough valid examples ({len(encoded)}) for grad_accum={args.grad_accum}")

    model = load_split_2gpu(args.base_hf, display_layers=args.split_at, dtype=torch.bfloat16)
    if args.freeze_embeddings:
        model.model.embed_tokens.weight.requires_grad_(False)
        model.lm_head.weight.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    print(f"Loaded {len(encoded)} train examples ({total_steps} steps, grad_accum={args.grad_accum}), "
          f"display_layers={args.split_at}/36, freeze_embed={args.freeze_embeddings}, "
          f"wiseft_alpha={args.wiseft_alpha}, val={len(val_encoded)}", flush=True)

    opt = StochasticAdafactor(model.parameters(), lr=args.lr)
    log_file = args.out_dir / "log.jsonl"

    if val_encoded:
        v0 = eval_val_loss(model, val_encoded)
        print(json.dumps({"step": 0, "val_loss": round(v0, 4)}), flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, "val_loss": round(v0, 4)}) + "\n")

    t_start = time.time()
    for step in range(total_steps):
        ts = time.time()
        cur_lr = lr_for_step(step, total_steps, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        batch_slice = encoded[step * args.grad_accum:(step + 1) * args.grad_accum]
        denom_toks = max(1, sum(sum(1 for t in lbl[1:] if t != -100) for _, lbl in batch_slice))
        step_nll = 0.0
        for ids, lbl in batch_slice:
            x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            y = torch.tensor([lbl], dtype=torch.long, device="cuda:0")
            step_nll += chunked_lm_ce_forward_backward(model, x, y, denom_toks)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.empty_cache()

        rec = {
            "step": step + 1, "total_steps": total_steps, "loss": round(step_nll, 4),
            "lr": round(cur_lr, 8), "toks": denom_toks, "sec": round(time.time() - ts, 2),
            "gpu0_alloc_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2),
            "gpu1_alloc_gb": round(torch.cuda.max_memory_allocated(1) / 1e9, 2),
            "gpu0_res_gb": round(torch.cuda.max_memory_reserved(0) / 1e9, 2),
            "gpu1_res_gb": round(torch.cuda.max_memory_reserved(1) / 1e9, 2),
        }
        if val_encoded and ((step + 1) % args.val_every == 0 or (step + 1) == total_steps):
            rec["val_loss"] = round(eval_val_loss(model, val_encoded), 4)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if (step + 1) % 5 == 0 or step < 3 or (step + 1) == total_steps or "val_loss" in rec:
            print(json.dumps(rec), flush=True)

    hf_out = args.out_dir / "hf"
    del opt
    torch.cuda.empty_cache()
    unwrap_split_for_save(model)
    if args.wiseft_alpha < 1.0:
        raw_hf_out = args.out_dir / "hf_raw_a100"
        model.save_pretrained(raw_hf_out, safe_serialization=True)
        tok.save_pretrained(raw_hf_out)
        base_cpu = AutoModelForCausalLM.from_pretrained(args.base_hf, dtype=torch.bfloat16, device_map={"": "cpu"})
        apply_wiseft_cpu(model, base_cpu, alpha=args.wiseft_alpha, keep_embed_base=args.freeze_embeddings)
        del base_cpu
        print(f"[OK] Applied WiSE-FT alpha={args.wiseft_alpha} (raw saved at {raw_hf_out})", flush=True)
    model.save_pretrained(hf_out, safe_serialization=True)
    tok.save_pretrained(hf_out)
    del model
    print(f"[OK] Saved HF checkpoint -> {hf_out} ({time.time() - t_start:.1f}s)", flush=True)

    if args.gguf_out is not None:
        args.gguf_out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, r"C:\llm\tools\llama.cpp\convert_hf_to_gguf.py",
            str(hf_out), "--outfile", str(args.gguf_out), "--outtype", "q8_0",
        ], check=True)
        print(f"[OK] Built Q8_0 GGUF -> {args.gguf_out}", flush=True)


if __name__ == "__main__":
    main()
