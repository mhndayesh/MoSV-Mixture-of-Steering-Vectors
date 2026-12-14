"""Zero-offload 2-Replica Windows ROCm SFT trainer for unified MoSV Story Expert.

Architecture (verified on dual RX 9070 XT 16 GB, native Windows ROCm):
  1. Pure-VRAM 26K+ sequence support on each 16 GB card (zero save_on_cpu / zero WDDM paging):
     - Streaming per-chunk `lm_head` + cross-entropy backward (`chunk_size=128`, 74 MiB peak buffer, bit-exact bf16 grad).
     - Token-tiled frozen SwiGLU MLP (`_TiledFrozenMLP`, `tile=2048`).
     - PyTorch C++ `F.rms_norm` + native `enable_gqa=True` SDPA (eliminates 1.18 GiB fp32 q_norm + 0.78 GiB 4x repeat_kv).
     - Explicit `torch.no_grad()` on frozen prefix Layers 0..8 + per-layer checkpointing on 9..35 + checkpointed final norm.
     - Verified on the dataset's longest 25,151-token example: 12.59 GiB alloc (12.67 GiB reserved) in 29.08s, 1.39 GiB RAM.
  2. Disk-backed binary token cache + bounded CPU prefetch ring buffer (`maxsize=2` batches):
     - Pre-tokenizes once across CPU cores into `_token_cache/tokens.bin` + tiny numpy index (~96 KB in RAM).
     - Background CPU prefetcher streams only 2 batches ahead from disk -> ~1.4-1.6 GiB RAM per worker (never 63 GB!).
  3. Calibrated LPT compute-cost load balancing across replicas:
     - Partitions each global batch by calibrated `cost(T, R)` (and pins T > 20,480 to Rank 0's 15.5 GiB card)
       so both cards finish each global batch within ~1-2s of each other.
  4. Shared-memory (`multiprocessing.shared_memory`) CPU gradient reduction + symmetric AdamW update:
     - Single supervisor with Windows `OwnedJob` (`KILL_ON_JOB_CLOSE`) spawns 2 isolated single-GPU workers.
     - 45 MiB fp32 expert gradients reduced in shared RAM (~15-25 ms, zero disk sync, zero weight broadcast).
     - Both ranks apply the identical token-weighted AdamW update + Frobenius norm clamp and verify bit-exact parity.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import random
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from mosv.config import CONFIG
from mosv.experts_qwen3 import LAYERS, Steer

DEFAULT_BASE_DIR = CONFIG.get("models", {}).get("qwen4b", {}).get("hf", "C:/llm/models/qwen3-4b-steer/hf")


# ---------------------------------------------------------------------------
# 1. Pure-VRAM Kernels (Bit-Exact Streaming CE, Tiled MLP, Fused RMSNorm+GQA)
# ---------------------------------------------------------------------------

def streaming_lm_head_ce_backward(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 128,
    base_hidden: torch.Tensor | None = None,
    kl_beta: float = 0.0,
) -> tuple[float, int]:
    """Exact cross-entropy (+ optional KL(p_steered || p_base) anchor) sum + backward into `hidden` using O(chunk_size * V) VRAM."""
    shift_y = labels[0, 1:]
    valid_idx = (shift_y != -100).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return 0.0, 0
    d_hidden = torch.zeros_like(hidden)
    total_loss_val = 0.0
    use_kl = base_hidden is not None and kl_beta > 0.0
    for start in range(0, n_valid, chunk_size):
        idx_chunk = valid_idx[start : start + chunk_size]
        h_chunk = hidden[0, idx_chunk, :].detach().requires_grad_(True)
        y_chunk = shift_y[idx_chunk]
        logits_chunk = F.linear(h_chunk, lm_head_weight).float()
        ce_chunk = F.cross_entropy(logits_chunk, y_chunk, reduction="sum")
        total_loss_val += float(ce_chunk.detach().item())
        if use_kl:
            with torch.no_grad():
                base_logp = F.log_softmax(F.linear(base_hidden[0, idx_chunk, :], lm_head_weight).float(), dim=-1)
            steer_logp = F.log_softmax(logits_chunk, dim=-1)
            kl_chunk = F.kl_div(base_logp, steer_logp, log_target=True, reduction="sum")
            loss_chunk = ce_chunk + float(kl_beta) * kl_chunk
        else:
            loss_chunk = ce_chunk
        loss_chunk.backward()
        d_hidden[0, idx_chunk, :] = h_chunk.grad
        del h_chunk, y_chunk, logits_chunk, ce_chunk, loss_chunk
    hidden.backward(d_hidden)
    del d_hidden
    return total_loss_val, n_valid


def streaming_lm_head_ce_eval(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[float, int]:
    """No-grad streaming cross-entropy sum for evaluation."""
    shift_y = labels[0, 1:]
    valid_idx = (shift_y != -100).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return 0.0, 0
    total_loss_val = 0.0
    for start in range(0, n_valid, chunk_size):
        idx_chunk = valid_idx[start : start + chunk_size]
        logits_chunk = F.linear(hidden[0, idx_chunk, :], lm_head_weight).float()
        loss_chunk = F.cross_entropy(logits_chunk, shift_y[idx_chunk], reduction="sum")
        total_loss_val += float(loss_chunk.item())
        del logits_chunk, loss_chunk
    return total_loss_val, n_valid


class _TiledFrozenMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_w, up_w, down_w, tile: int):
        ctx.save_for_backward(x)
        ctx.weights = (gate_w, up_w, down_w)
        ctx.tile = tile
        T = x.shape[1]
        out = torch.empty_like(x)
        for s in range(0, T, tile):
            e = min(s + tile, T)
            xs = x[:, s:e, :]
            out[:, s:e, :] = F.linear(F.silu(F.linear(xs, gate_w)) * F.linear(xs, up_w), down_w)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        gate_w, up_w, down_w = ctx.weights
        tile = ctx.tile
        T = x.shape[1]
        grad_x = torch.empty_like(x)
        with torch.enable_grad():
            for s in range(0, T, tile):
                e = min(s + tile, T)
                xs = x[:, s:e, :].detach().requires_grad_(True)
                ys = F.linear(F.silu(F.linear(xs, gate_w)) * F.linear(xs, up_w), down_w)
                (gxs,) = torch.autograd.grad(ys, xs, grad_out[:, s:e, :])
                grad_x[:, s:e, :] = gxs
                del xs, ys, gxs
        return grad_x, None, None, None, None


def install_fast_qwen3_kernels(model, mlp_tile: int = 2048) -> None:
    """Install token-tiled frozen MLP, C++ F.rms_norm, and native enable_gqa=True SDPA."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    for layer in model.model.layers:
        mlp = layer.mlp
        gw, uw, dw = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight

        def _tiled_fwd(x, _gw=gw, _uw=uw, _dw=dw, _tile=mlp_tile):
            if not x.requires_grad:
                T = x.shape[1]
                if T <= _tile:
                    return F.linear(F.silu(F.linear(x, _gw)) * F.linear(x, _uw), _dw)
                out = torch.empty_like(x)
                for s in range(0, T, _tile):
                    e = min(s + _tile, T)
                    xs = x[:, s:e, :]
                    out[:, s:e, :] = F.linear(F.silu(F.linear(xs, _gw)) * F.linear(xs, _uw), _dw)
                return out
            return _TiledFrozenMLP.apply(x, _gw, _uw, _dw, _tile)

        mlp.forward = _tiled_fwd

    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen3RMSNorm":
            eps = mod.variance_epsilon
            w = mod.weight
            n_shape = (w.shape[0],)

            def _fast_rms(x, _ns=n_shape, _w=w, _eps=eps):
                return F.rms_norm(x, _ns, _w, _eps)

            mod.forward = _fast_rms

    for layer in model.model.layers:
        attn = layer.self_attn
        head_dim = attn.head_dim
        scaling = attn.scaling

        def _fast_attn(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, cache_position=None, _a=attn, _hd=head_dim, _sc=scaling, **kw):
            bsz, q_len, _ = hidden_states.shape
            h_shape = (bsz, q_len, -1, _hd)
            q = _a.q_norm(_a.q_proj(hidden_states).view(h_shape)).transpose(1, 2)
            k = _a.k_norm(_a.k_proj(hidden_states).view(h_shape)).transpose(1, 2)
            v = _a.v_proj(hidden_states).view(h_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=_sc, enable_gqa=True)
            out = out.transpose(1, 2).reshape(bsz, q_len, -1)
            return _a.o_proj(out), None

        attn.forward = _fast_attn


def forward_qwen3_steered(
    model,
    ids_t: torch.Tensor,
    first_grad_layer: int,
    train_mode: bool = True,
    steer=None,
    need_base: bool = False,
):
    """Run Layers 0..first_grad_layer-1 under no_grad (shared with optional base KL pass),
    then Layers first_grad_layer..N-1 with adaptive checkpoint stride + final norm."""
    T = ids_t.shape[1]
    pos_ids = torch.arange(T, device=ids_t.device, dtype=torch.long).unsqueeze(0)
    all_layers = model.model.layers
    n_layers = len(all_layers)

    if not train_mode:
        with torch.no_grad():
            h = model.model.embed_tokens(ids_t)
            pos_emb = model.model.rotary_emb(h, pos_ids)
            for i in range(n_layers):
                o = all_layers[i](h, position_embeddings=pos_emb, position_ids=pos_ids)
                h = o[0] if isinstance(o, tuple) else o
            return model.model.norm(h)

    with torch.no_grad():
        h_prefix = model.model.embed_tokens(ids_t)
        pos_emb = model.model.rotary_emb(h_prefix, pos_ids)
        for i in range(0, first_grad_layer):
            o = all_layers[i](h_prefix, position_embeddings=pos_emb, position_ids=pos_ids)
            h_prefix = o[0] if isinstance(o, tuple) else o

        h_base = None
        if need_base and steer is not None:
            old_dial = steer.dial
            steer.dial = 0.0
            hb = h_prefix
            for i in range(first_grad_layer, n_layers):
                o = all_layers[i](hb, position_embeddings=pos_emb, position_ids=pos_ids)
                hb = o[0] if isinstance(o, tuple) else o
            h_base = model.model.norm(hb)
            steer.dial = old_dial

    h = h_prefix.detach().requires_grad_(True)
    # Adaptive checkpoint stride for deep-start self-settled experts (first_grad_layer >= 14):
    # - T <= 2048: no checkpoint (~9.9-10.3 GiB, safe on 11.8 GiB display GPU 1 even with KL)
    # - 2048 < T <= 3584: checkpoint every 2nd layer (~10.0-10.6 GiB)
    # - T > 3584: full checkpoint (safe up to 25k tokens)
    if first_grad_layer >= 14 and T <= 2048:
        for i in range(first_grad_layer, n_layers):
            o = all_layers[i](h, position_embeddings=pos_emb, position_ids=pos_ids)
            h = o[0] if isinstance(o, tuple) else o
        h_out = model.model.norm(h)
        return (h_out, h_base) if need_base else h_out

    ckpt_stride = 2 if (first_grad_layer >= 14 and T <= 3584) else 1
    for i in range(first_grad_layer, n_layers):
        lyr = all_layers[i]
        if ckpt_stride == 1 or ((i - first_grad_layer) % ckpt_stride == 0):
            def _run_one(x, _lyr=lyr, _pe=pos_emb, _pi=pos_ids):
                o = _lyr(x, position_embeddings=_pe, position_ids=_pi)
                return o[0] if isinstance(o, tuple) else o

            h = checkpoint(_run_one, h, use_reentrant=False)
        else:
            o = lyr(h, position_embeddings=pos_emb, position_ids=pos_ids)
            h = o[0] if isinstance(o, tuple) else o
    h_out = model.model.norm(h) if ckpt_stride > 1 else checkpoint(model.model.norm, h, use_reentrant=False)
    return (h_out, h_base) if need_base else h_out


# ---------------------------------------------------------------------------
# 2. Disk-Backed Binary Token Cache + Bounded Multi-Core CPU Prefetcher
# ---------------------------------------------------------------------------

def encode_sft_example(tok, prompt: str, reference: str, max_tokens: int) -> tuple[list[int], int] | None:
    """Return `(full_ids, prompt_len)`. Supports intact chapters up to `max_tokens` (default 26,624)."""
    p_ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if not isinstance(p_ids, list):
        p_ids = list(p_ids["input_ids"])
    r_ids = tok.encode(reference, add_special_tokens=False)
    if tok.eos_token_id is not None:
        r_ids = r_ids + [tok.eos_token_id]
    if len(r_ids) < 16:
        return None
    if max_tokens > 0 and (len(p_ids) + len(r_ids) > max_tokens):
        budget_p = max_tokens - len(r_ids)
        if budget_p >= 256:
            head = min(192, budget_p // 3)
            p_ids = p_ids[:head] + p_ids[-(budget_p - head) :]
        else:
            if len(p_ids) > 256:
                p_ids = p_ids[:128] + p_ids[-128:]
            r_ids = r_ids[: max_tokens - len(p_ids)]
    return p_ids + r_ids, len(p_ids)


class DiskTokenDataset:
    """Memory-lean disk-backed dataset: keeps only a tiny (N, 3) int64 index (~148 KB for 6,172 rows) in RAM."""

    def __init__(self, bin_path: Path, index_arr: np.ndarray):
        self.bin_path = bin_path
        # columns: [token_offset, seq_len, prompt_len]
        self.index = index_arr
        self._mmap = np.memmap(self.bin_path, dtype=np.int32, mode="r")

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def seq_len(self, idx: int) -> int:
        return int(self.index[idx, 1])

    def target_len(self, idx: int) -> int:
        return int(self.index[idx, 1] - self.index[idx, 2])

    def total_target_tokens(self) -> int:
        return int((self.index[:, 1] - self.index[:, 2]).sum())

    def max_seq_len(self) -> int:
        return int(self.index[:, 1].max()) if len(self) else 0

    def get_tensors(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        off, slen, plen = int(self.index[idx, 0]), int(self.index[idx, 1]), int(self.index[idx, 2])
        arr = np.array(self._mmap[off : off + slen], dtype=np.int64, copy=True)
        ids_cpu = torch.from_numpy(arr).unsqueeze(0)
        lbl_arr = arr.copy()
        lbl_arr[:plen] = -100
        lbl_cpu = torch.from_numpy(lbl_arr).unsqueeze(0)
        return ids_cpu, lbl_cpu, slen, slen - plen


def build_or_load_disk_cache(
    paths: list[Path],
    base_dir: str,
    cache_dir: Path,
    tag: str,
    max_tokens: int,
    max_examples: int = 0,
    seed: int = 42,
    tok=None,
) -> DiskTokenDataset:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig_src = json.dumps(
        {
            "files": [(str(p.resolve()), p.stat().st_size, int(p.stat().st_mtime)) for p in paths],
            "base": str(Path(base_dir).resolve()),
            "max_tokens": max_tokens,
            "max_examples": max_examples,
            "seed": seed,
        },
        sort_keys=True,
    )
    sig = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:12]
    bin_path = cache_dir / f"{tag}_{sig}.tokens.bin"
    idx_path = cache_dir / f"{tag}_{sig}.index.npy"

    if bin_path.is_file() and idx_path.is_file():
        idx_arr = np.load(idx_path)
        return DiskTokenDataset(bin_path, idx_arr)

    print(f"[cache] building disk token cache {bin_path.name} using multi-core CPU workers...", flush=True)
    tok = tok if tok is not None else AutoTokenizer.from_pretrained(base_dir)
    raw = []
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("reference"):
                    raw.append((r["prompt"], r["reference"]))

    rng = random.Random(seed)
    rng.shuffle(raw)
    if max_examples > 0:
        raw = raw[:max_examples]

    n_workers = min(12, max(2, (os.cpu_count() or 4) - 2))

    def _enc(pair):
        return encode_sft_example(tok, pair[0], pair[1], max_tokens=max_tokens)

    index_rows = []
    offset = 0
    tmp_bin = bin_path.with_suffix(".bin.tmp")
    with tmp_bin.open("wb") as bf, concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_enc, raw, chunksize=32):
            if res is None:
                continue
            ids, plen = res
            arr = np.asarray(ids, dtype=np.int32)
            bf.write(arr.tobytes())
            slen = int(arr.shape[0])
            index_rows.append((offset, slen, plen))
            offset += slen

    tmp_bin.replace(bin_path)
    idx_arr = np.asarray(index_rows, dtype=np.int64)
    tmp_idx = idx_path.with_suffix(".tmp.npy")
    np.save(tmp_idx, idx_arr)
    tmp_idx.replace(idx_path)
    del raw, tok
    return DiskTokenDataset(bin_path, idx_arr)


def estimate_example_cost(seq_len: int, target_len: int) -> float:
    """Calibrated single-card forward+backward seconds on RX 9070 XT (fitted to 14.05s @ 17.4k and 29.08s @ 25.15k)."""
    t_k = seq_len / 1000.0
    r_k = target_len / 1000.0
    return 0.14 * t_k + 0.039 * (t_k * t_k) + 0.08 * r_k


def partition_batch_lpt(
    dataset: DiskTokenDataset,
    batch_indices: list[int],
    world_size: int,
    rank0_prefer_above: int = 20480,
) -> list[list[int]]:
    """Assign a global batch across `world_size` replicas by calibrated processing time (Longest-Processing-Time-first).

    Ultra-long sequences (>20,480 tokens, 17 total in dataset) are placed on Rank 0 (15.5 GiB secondary card) first,
    and remaining items fill the lighter bin so both cards finish at nearly the exact same instant.
    """
    if world_size <= 1:
        return [batch_indices]

    bins: list[list[int]] = [[] for _ in range(world_size)]
    loads = [0.0] * world_size

    scored = []
    for idx in batch_indices:
        slen = dataset.seq_len(idx)
        tlen = dataset.target_len(idx)
        scored.append((estimate_example_cost(slen, tlen), slen, idx))
    scored.sort(key=lambda x: (-x[0], -x[1]))

    for cost, slen, idx in scored:
        if slen > rank0_prefer_above:
            target_rank = 0
        else:
            target_rank = min(range(world_size), key=lambda r: loads[r])
        bins[target_rank].append(idx)
        loads[target_rank] += cost
    return bins


class BatchPrefetcher:
    """Background CPU thread that streams only `prefetch_batches` (default 2) ahead from disk into bounded RAM."""

    def __init__(self, dataset: DiskTokenDataset, step_batches: list[list[int]], prefetch_batches: int = 2):
        self.dataset = dataset
        self.step_batches = step_batches
        self.q: queue.Queue = queue.Queue(maxsize=max(1, prefetch_batches))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for indices in self.step_batches:
                if self._stop.is_set():
                    break
                items = [self.dataset.get_tensors(i) for i in indices]
                while not self._stop.is_set():
                    try:
                        self.q.put(items, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        finally:
            self.q.put(None)

    def next_batch(self):
        return self.q.get()

    def close(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# 3. Shared-Memory 2-Rank CPU Gradient All-Reduce + Windows Job Object
# ---------------------------------------------------------------------------

class OwnedJob:
    """Windows Job Object (`KILL_ON_JOB_CLOSE`) so stopping the supervisor cleans up both GPU workers immediately.
    On Linux/macOS it is a no-op: workers are killed explicitly in run_supervisor's `finally`."""

    def __init__(self):
        self.handle = None
        if sys.platform != "win32":
            return
        from ctypes import wintypes

        class BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOp", "WriteOp", "OtherOp", "ReadBytes", "WriteBytes", "OtherBytes")]

        class EXT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC),
                ("IoInfo", IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.api.CreateJobObjectW.restype = wintypes.HANDLE
        self.api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = EXT()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, proc: subprocess.Popen) -> None:
        if self.handle is None:
            return
        from ctypes import wintypes

        if not self.api.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(proc._handle))):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


class SharedGradReducer:
    """Lockstep 2-rank CPU shared-memory reducer (~15-25 ms for 45 MiB fp32 gradients, zero disk I/O).

    Layout per rank inside SharedMemory:
      - `meta`: 8 float64 scalars `[loss_sum, tok_sum, compute_sec, peak_vram_gb, proc_ram_gb, weight_checksum, step_id, n_examples]`
      - `grads`: `n_params` float32 values
    Barrier uses a persistent TCP loopback connection between Rank 0 and Rank 1 sending 8-byte step tokens.
    """

    META_FLOATS = 8

    def __init__(self, rank: int, shm_name: str, n_params: int, port: int):
        self.rank = rank
        self.n_params = n_params
        self.meta_bytes = self.META_FLOATS * 8
        self.grad_bytes = n_params * 4
        self.slot_bytes = ((self.meta_bytes + self.grad_bytes + 63) // 64) * 64
        self.shm = shared_memory.SharedMemory(name=shm_name, create=False)

        if rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", port))
            srv.listen(1)
            srv.settimeout(300.0)
            self.sock, _ = srv.accept()
            srv.close()
        else:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(300.0)
            deadline = time.monotonic() + 180.0
            while True:
                try:
                    s.connect(("127.0.0.1", port))
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.05)
            self.sock = s
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(900.0)

    def _views(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        base = r * self.slot_bytes
        meta = np.ndarray((self.META_FLOATS,), dtype=np.float64, buffer=self.shm.buf, offset=base)
        grads = np.ndarray((self.n_params,), dtype=np.float32, buffer=self.shm.buf, offset=base + self.meta_bytes)
        return meta, grads

    def _barrier(self, tag: int) -> float:
        t0 = time.perf_counter()
        pkt = struct.pack("<q", tag)
        if self.rank == 0:
            got = self._recv_exact(8)
            peer_tag = struct.unpack("<q", got)[0]
            if peer_tag != tag:
                raise RuntimeError(f"Barrier mismatch: rank0={tag}, rank1={peer_tag}")
            wait_s = time.perf_counter() - t0
            self.sock.sendall(pkt)
        else:
            self.sock.sendall(pkt)
            got = self._recv_exact(8)
            peer_tag = struct.unpack("<q", got)[0]
            if peer_tag != tag:
                raise RuntimeError(f"Barrier mismatch: rank1={tag}, rank0={peer_tag}")
            wait_s = time.perf_counter() - t0
        return wait_s

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("Peer rank closed barrier socket unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def all_reduce_step(
        self,
        step_id: int,
        params: list[torch.Tensor],
        loss_sum: float,
        tok_sum: int,
        compute_sec: float,
        peak_vram_gb: float,
        proc_ram_gb: float,
        n_examples: int,
    ) -> dict:
        my_meta, my_grads = self._views(self.rank)
        peer_meta, peer_grads = self._views(1 - self.rank)

        # Copy local GPU gradients into our shared-memory slot
        t_sync0 = time.perf_counter()
        offset = 0
        for p in params:
            numel = p.numel()
            if p.grad is None:
                my_grads[offset : offset + numel] = 0.0
            else:
                my_grads[offset : offset + numel] = p.grad.detach().float().cpu().numpy().ravel()
            offset += numel

        my_meta[:] = [loss_sum, float(tok_sum), compute_sec, peak_vram_gb, proc_ram_gb, 0.0, float(step_id), float(n_examples)]
        copy_in_s = time.perf_counter() - t_sync0

        # Barrier 1: both ranks have written their slot
        wait_s = self._barrier(step_id * 2 + 1)

        t_red0 = time.perf_counter()
        tot_loss = float(my_meta[0] + peer_meta[0])
        tot_tok = int(round(my_meta[1] + peer_meta[1]))
        inv_tok = 1.0 / max(tot_tok, 1)

        # Sum both slots in CPU RAM and write reduced token-weighted gradient back into local GPU params
        combined = (my_grads + peer_grads) * np.float32(inv_tok)
        offset = 0
        for p in params:
            numel = p.numel()
            g_cpu = torch.from_numpy(combined[offset : offset + numel]).view_as(p)
            p.grad = g_cpu.to(p.device, dtype=p.dtype)
            offset += numel

        p_comp = float(peer_meta[2])
        p_vram = float(peer_meta[3])
        p_ram = float(peer_meta[4])
        p_n = int(round(peer_meta[7]))
        red_s = time.perf_counter() - t_red0

        # Barrier 2: neither rank overwrites its slot before the peer finishes reading
        _ = self._barrier(step_id * 2 + 2)
        sync_ms = (copy_in_s + red_s) * 1000.0
        return {
            "tot_loss": tot_loss,
            "tot_tok": tot_tok,
            "wait_s": wait_s,
            "sync_ms": sync_ms,
            "peer_compute_s": p_comp,
            "peer_vram_gb": p_vram,
            "peer_ram_gb": p_ram,
            "peer_n": p_n,
        }

    def sync_layer_ratios(self, ratios: dict[int, float], layers: tuple[int, ...]) -> dict[int, float]:
        """Exchange per-layer runtime envelope ratios between replicas and return bit-identical elementwise max."""
        n = len(layers)
        mine = [float(ratios.get(l, 0.0)) for l in layers]
        fmt = f"<{n}d"
        pkt = struct.pack(fmt, *mine)
        if self.rank == 0:
            got = self._recv_exact(8 * n)
            self.sock.sendall(pkt)
        else:
            self.sock.sendall(pkt)
            got = self._recv_exact(8 * n)
        peer = struct.unpack(fmt, got)
        return {l: max(a, b) for l, a, b in zip(layers, mine, peer)}

    def verify_weight_parity(self, step_id: int, params: list[torch.Tensor]) -> float:
        """Verify both replicas hold bit-identical expert weights."""
        my_meta, my_grads = self._views(self.rank)
        peer_meta, peer_grads = self._views(1 - self.rank)
        offset = 0
        for p in params:
            numel = p.numel()
            my_grads[offset : offset + numel] = p.detach().float().cpu().numpy().ravel()
            offset += numel
        my_meta[6] = float(step_id)
        self._barrier(1_000_000 + step_id * 2 + 1)
        max_diff = float(np.max(np.abs(my_grads - peer_grads)))
        self._barrier(1_000_000 + step_id * 2 + 2)
        if max_diff != 0.0:
            raise RuntimeError(f"Replica weight divergence at step {step_id}: max_diff={max_diff}")
        return max_diff

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
        try:
            self.shm.close()
        except OSError:
            pass


def save_checkpoint(
    path: Path,
    steer: Steer,
    opt: torch.optim.Optimizer,
    step: int,
    epoch: int,
    best_eval: float,
    meta: dict,
    keep_last_steps: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "classes": steer.classes,
            "ff": steer.ff,
            "width": steer.width,
            "layers": steer.layers,
            "gate_cap": steer.gate_cap,
            "down_cap": steer.down_cap,
            "experts": {layer: {k: v.detach().float().cpu() for k, v in parts.items()} for layer, parts in steer.experts.items()},
            "gate": {l: g.detach().float().cpu() for l, g in steer.gate.items()},
            "optimizer": opt.state_dict(),
            "step": step,
            "epoch": epoch,
            "best_eval": best_eval,
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)
    if keep_last_steps > 0 and path.name.startswith("steer_sft_step_"):
        step_files = sorted(path.parent.glob("steer_sft_step_*.pt"))
        for old in step_files[:-keep_last_steps]:
            try:
                old.unlink()
            except OSError:
                pass


def load_expert_weights_(steer: Steer, ckpt_path: str | Path, device: str) -> dict:
    """Copy expert matrices from a saved checkpoint into `steer` in-place and return the raw checkpoint dict."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for layer, parts in ckpt["experts"].items():
            for k, v in parts.items():
                steer.experts[int(layer)][k].copy_(v.to(device, dtype=steer.experts[int(layer)][k].dtype))
    return ckpt


# ---------------------------------------------------------------------------
# 4. Isolated Single-GPU Replica Worker & Supervisor Entry Points
# ---------------------------------------------------------------------------

def run_worker(args) -> None:
    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1, f"Worker rank {args.worker_rank} must see exactly 1 GPU, saw {torch.cuda.device_count()}"
    device = "cuda:0"
    cap_gb = args.vram_cap_gpu0 if args.worker_rank == 0 else args.vram_cap_gpu1
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if sys.platform == "win32":  # WDDM eviction cliff; Linux CUDA has no such cliff, so use the whole card
        frac = min(0.97, max(0.25, cap_gb / tot_gb))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    else:
        cap_gb = tot_gb

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "_token_cache"
    train_ds = build_or_load_disk_cache([Path(p) for p in args.data], args.base_dir, cache_dir, "train", args.max_tokens, args.max_examples, args.seed)
    eval_ds = build_or_load_disk_cache([Path(args.eval_data)], args.base_dir, cache_dir, "eval", args.max_tokens, 0, args.seed) if (args.eval_data and args.worker_rank == 0) else None

    if args.worker_rank == 0:
        print(
            f"[sft] train={len(train_ds):,} examples ({train_ds.total_target_tokens()/1e6:.2f}M target tok, max_seq={train_ds.max_seq_len():,} tok) | "
            f"caps=({args.vram_cap_gpu0:.1f} GiB, {args.vram_cap_gpu1:.1f} GiB) | zero RAM offload",
            flush=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    install_fast_qwen3_kernels(model, mlp_tile=4096)

    steer_layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip()) if getattr(args, "layers", "") else LAYERS
    first_layer = min(steer_layers)
    down_cap = float(args.down_scale * math.sqrt(int(model.config.hidden_size))) if getattr(args, "down_scale", 0.0) > 0.0 else None
    steer = Steer(
        classes=["none", "story"],
        width=int(model.config.hidden_size),
        device=device,
        ff=args.ff,
        layers=steer_layers,
        down_cap=down_cap,
        seed=args.seed,
        force_expert=1,
        max_mlp_ratio=getattr(args, "max_mlp_ratio", 0.12),
    )
    steer.attach(model)
    params = steer.parameters()
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    start_step = 0
    best_eval = float("inf")
    if args.resume and args.init_weights:
        raise ValueError("Specify at most one of --resume and --init-weights")
    if args.resume:
        ckpt = load_expert_weights_(steer, args.resume, device)
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        best_eval = float(ckpt.get("best_eval", float("inf")))
        if args.worker_rank == 0:
            print(f"[sft] resumed from {args.resume} at step {start_step} (best_eval={best_eval:.4f})", flush=True)
    elif args.init_weights:
        load_expert_weights_(steer, args.init_weights, device)
        if args.worker_rank == 0:
            print(f"[sft] initialized expert weights from {args.init_weights} (fresh AdamW + step=0 cosine schedule)", flush=True)

    reducer = SharedGradReducer(args.worker_rank, args.shm_name, n_params, args.sync_port) if args.world_size > 1 else None
    proc = psutil.Process()

    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs

    def lr_for_step(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * (step_idx + 1) / max(args.warmup_steps, 1)
        prog = min(max((step_idx - args.warmup_steps) / max(total_steps - args.warmup_steps, 1), 0.0), 1.0)
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def run_eval(step_idx: int) -> float:
        if eval_ds is None or len(eval_ds) == 0:
            return float("nan")
        tot_l, tot_t = 0.0, 0
        with torch.no_grad():
            for i in range(len(eval_ds)):
                ids_cpu, lbl_cpu, _, _ = eval_ds.get_tensors(i)
                ids_t = ids_cpu.to(device, non_blocking=True)
                lbl_t = lbl_cpu.to(device, non_blocking=True)
                h = forward_qwen3_steered(model, ids_t, first_layer, train_mode=False)
                l_val, n_tok = streaming_lm_head_ce_eval(h, model.lm_head.weight, lbl_t, chunk_size=256)
                tot_l += l_val
                tot_t += n_tok
                del ids_cpu, lbl_cpu, ids_t, lbl_t, h
        val = tot_l / max(tot_t, 1)
        print(f"[sft] EVAL step={step_idx} | eval_loss={val:.4f} | ppl={math.exp(min(val, 20)):.2f}", flush=True)
        return val

    try:
        if reducer is not None:
            reducer.verify_weight_parity(start_step, params)
        if start_step == 0 and args.worker_rank == 0 and eval_ds is not None:
            best_eval = min(best_eval, run_eval(0))

        log_path = out_dir / "sft_log.jsonl"
        step = start_step
        t_run0 = time.perf_counter()

        for epoch in range(args.epochs):
            rng = random.Random(args.seed + epoch)
            order = list(range(len(train_ds)))
            rng.shuffle(order)

            # Length-bucketed megabatching: sort within 16-batch windows so GPU 0 & GPU 1
            # receive matched sequence lengths (eliminates 15-20s straggler GPU idle wait),
            # then shuffle batch order so training stays unbiased.
            mega_sz = max(args.batch_size, args.batch_size * 16)
            batches: list[list[int]] = []
            for m_start in range(0, len(order), mega_sz):
                chunk = order[m_start : m_start + mega_sz]
                chunk.sort(key=lambda idx: train_ds.seq_len(idx), reverse=True)
                for b_start in range(0, len(chunk), args.batch_size):
                    batches.append(chunk[b_start : b_start + args.batch_size])
            rng.shuffle(batches)

            # Build deterministic LPT-balanced schedule for every step in this epoch
            my_step_batches: list[list[int]] = []
            global_step = epoch * steps_per_epoch
            for batch_idx in batches:
                global_step += 1
                if global_step <= start_step:
                    continue
                bins = partition_batch_lpt(train_ds, batch_idx, args.world_size, rank0_prefer_above=12288)
                my_step_batches.append(bins[args.worker_rank])

            if not my_step_batches:
                continue

            prefetcher = BatchPrefetcher(train_ds, my_step_batches, prefetch_batches=2)
            try:
                while True:
                    local_items = prefetcher.next_batch()
                    if local_items is None:
                        break
                    step_t0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.reset_peak_memory_stats(0)

                    comp_t0 = time.perf_counter()
                    loss_sum = 0.0
                    tok_sum = 0
                    for ids_cpu, lbl_cpu, slen, _ in local_items:
                        if slen > 10000 or (torch.cuda.memory_reserved(0) > (cap_gb - 0.8) * (1024 ** 3)):
                            torch.cuda.empty_cache()
                        ids_t = ids_cpu.to(device, non_blocking=True)
                        lbl_t = lbl_cpu.to(device, non_blocking=True)
                        use_kl = getattr(args, "kl_beta", 0.0) > 0.0
                        steer.track_envelope = steer.max_mlp_ratio > 0.0
                        if use_kl:
                            h, h_base = forward_qwen3_steered(
                                model, ids_t, first_layer, train_mode=True, steer=steer, need_base=True
                            )
                        else:
                            h = forward_qwen3_steered(model, ids_t, first_layer, train_mode=True)
                            h_base = None
                        steer.track_envelope = False
                        l_val, n_tok = streaming_lm_head_ce_backward(
                            h, model.lm_head.weight, lbl_t,
                            chunk_size=args.chunk_size,
                            base_hidden=h_base,
                            kl_beta=getattr(args, "kl_beta", 0.0),
                        )
                        loss_sum += l_val
                        tok_sum += n_tok
                        del ids_t, lbl_t, h, h_base
                        if slen > 10000:
                            torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    compute_sec = time.perf_counter() - comp_t0
                    n_local = len(local_items)
                    del local_items

                    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
                    if torch.cuda.memory_reserved(0) > (cap_gb - 0.8) * (1024 ** 3):
                        torch.cuda.empty_cache()
                    ram_gb = round(proc.memory_info().rss / (1024 ** 3), 2)
                    next_step = step + 1

                    if reducer is not None:
                        red = reducer.all_reduce_step(next_step, params, loss_sum, tok_sum, compute_sec, peak_vram, ram_gb, n_local)
                        tot_loss = red["tot_loss"]
                        tot_tok = red["tot_tok"]
                        wait_s = red["wait_s"]
                        sync_ms = red["sync_ms"]
                    else:
                        tot_loss, tot_tok = loss_sum, tok_sum
                        inv_tok = 1.0 / max(tot_tok, 1)
                        for p in params:
                            if p.grad is not None:
                                p.grad.mul_(inv_tok)
                        wait_s, sync_ms = 0.0, 0.0
                        red = {"peer_compute_s": 0.0, "peer_vram_gb": 0.0, "peer_ram_gb": 0.0, "peer_n": 0}

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item())
                    cur_lr = lr_for_step(step)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    steer.clamp_norms_()
                    if getattr(args, "max_mlp_ratio", 0.0) > 0.0:
                        if reducer is not None:
                            steer._last_ratios = reducer.sync_layer_ratios(steer._last_ratios, steer.layers)
                        steer.project_envelope_(args.max_mlp_ratio)
                    step = next_step

                    if args.worker_rank == 0:
                        dt = time.perf_counter() - step_t0
                        mean_loss = tot_loss / max(tot_tok, 1)
                        tok_s = tot_tok / max(dt, 1e-6)
                        rec = {
                            "step": step,
                            "epoch": epoch + 1,
                            "loss": round(mean_loss, 4),
                            "ppl": round(math.exp(min(mean_loss, 20)), 2),
                            "lr": round(cur_lr, 7),
                            "grad_norm": round(grad_norm, 4),
                            "target_toks": tot_tok,
                            "tok_s": round(tok_s, 1),
                            "sec": round(dt, 2),
                            "compute_s": [round(compute_sec, 2), round(red["peer_compute_s"], 2)],
                            "rank0_wait_s": round(wait_s, 3),
                            "sync_ms": round(sync_ms, 1),
                            "split": [n_local, red["peer_n"]],
                            "vram_gb": [peak_vram, round(red["peer_vram_gb"], 2)],
                            "ram_gb": [ram_gb, round(red["peer_ram_gb"], 2)],
                        }
                        with log_path.open("a", encoding="utf-8") as lf:
                            lf.write(json.dumps(rec) + "\n")
                        print(
                            f"[sft] step {step:4d}/{total_steps} | loss={mean_loss:.4f} (ppl={rec['ppl']:.2f}) | "
                            f"{tok_s:.0f} tgt tok/s | {dt:.1f}s (comp={compute_sec:.1f}/{red['peer_compute_s']:.1f}s, wait={wait_s:.2f}s, sync={sync_ms:.1f}ms) | "
                            f"split={n_local}+{red['peer_n']} | vram={peak_vram}/{red['peer_vram_gb']:.2f} GiB | ram={ram_gb}+{red['peer_ram_gb']:.2f} GiB",
                            flush=True,
                        )

                    if args.eval_every > 0 and (step % args.eval_every == 0):
                        if reducer is not None:
                            reducer.verify_weight_parity(step, params)
                        if args.worker_rank == 0:
                            ev = run_eval(step)
                            save_checkpoint(
                                out_dir / f"steer_sft_step_{step:04d}.pt",
                                steer,
                                opt,
                                step,
                                epoch + 1,
                                best_eval,
                                rec,
                                keep_last_steps=args.keep_last_steps,
                            )
                            if not math.isnan(ev) and ev < best_eval:
                                best_eval = ev
                                save_checkpoint(out_dir / "steer_sft_best.pt", steer, opt, step, epoch + 1, best_eval, rec)
            finally:
                prefetcher.close()

        if reducer is not None:
            max_diff = reducer.verify_weight_parity(step + 10000, params)
        else:
            max_diff = 0.0

        if args.worker_rank == 0:
            final_ev = run_eval(step)
            if not math.isnan(final_ev) and final_ev < best_eval:
                best_eval = final_ev
                save_checkpoint(out_dir / "steer_sft_best.pt", steer, opt, step, args.epochs, best_eval, {"final_eval": final_ev})
            save_checkpoint(out_dir / "steer_sft_final.pt", steer, opt, step, args.epochs, best_eval, {"final_eval": final_ev, "parity_diff": max_diff})
            print(
                f"[sft] DONE in {(time.perf_counter()-t_run0)/60:.1f}m | best_eval={best_eval:.4f} | replica_max_diff={max_diff:.1e} | saved {out_dir / 'steer_sft_final.pt'}",
                flush=True,
            )
    finally:
        if reducer is not None:
            reducer.close()


def run_supervisor(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_token_cache"

    # Pre-build disk token cache ONCE in supervisor before spawning workers so workers mmap instantly (~0.1s)!
    build_or_load_disk_cache([Path(p) for p in args.data], args.base_dir, cache_dir, "train", args.max_tokens, args.max_examples, args.seed)
    if args.eval_data:
        build_or_load_disk_cache([Path(args.eval_data)], args.base_dir, cache_dir, "eval", args.max_tokens, 0, args.seed)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    world_size = len(gpu_ids)
    assert world_size in (1, 2), f"Expected 1 or 2 GPUs, got {gpu_ids}"

    steer_layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip()) if getattr(args, "layers", "") else LAYERS
    # len(steer_layers) * 3 matrices (gate, up, down) * hidden_size * ff (hidden_size read from the model, not hardcoded)
    cfg = json.loads((Path(args.base_dir) / "config.json").read_text(encoding="utf-8"))
    width = int(cfg.get("hidden_size") or cfg.get("text_config", {}).get("hidden_size") or 2560)
    n_params = len(steer_layers) * 3 * width * args.ff
    slot_bytes = (((8 * 8) + (n_params * 4) + 63) // 64) * 64
    shm = shared_memory.SharedMemory(create=True, size=slot_bytes * max(2, world_size))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    job = OwnedJob()
    procs: list[subprocess.Popen] = []
    try:
        for rank, phys_gpu in enumerate(gpu_ids):
            env = os.environ.copy()
            for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                env.pop(k, None)
            env["HIP_VISIBLE_DEVICES"] = str(phys_gpu)
            env["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
            if torch.version.hip:  # AMD ROCm only
                env["ROCM_SDK_TARGET_FAMILY"] = "gfx120X-all"
                env["ROCM_BOOTSTRAP_DISABLE_DETECTION"] = "1"
                env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
                env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.9,max_split_size_mb:128"
            else:
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                sys.executable,
                "-m",
                "mosv.sft_experts",
                "--worker",
                "--worker-rank",
                str(rank),
                "--world-size",
                str(world_size),
                "--shm-name",
                shm.name,
                "--sync-port",
                str(port),
                "--out-dir",
                str(out_dir),
                "--base-dir",
                str(args.base_dir),
                "--ff",
                str(args.ff),
                "--layers",
                str(args.layers),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--min-lr-ratio",
                str(args.min_lr_ratio),
                "--warmup-steps",
                str(args.warmup_steps),
                "--weight-decay",
                str(args.weight_decay),
                "--grad-clip",
                str(args.grad_clip),
                "--max-tokens",
                str(args.max_tokens),
                "--vram-cap-gpu0",
                str(args.vram_cap_gpu0),
                "--vram-cap-gpu1",
                str(args.vram_cap_gpu1),
                "--chunk-size",
                str(args.chunk_size),
                "--eval-every",
                str(args.eval_every),
                "--keep-last-steps",
                str(args.keep_last_steps),
                "--max-examples",
                str(args.max_examples),
                "--seed",
                str(args.seed),
                "--kl-beta",
                str(args.kl_beta),
                "--down-scale",
                str(args.down_scale),
                "--max-mlp-ratio",
                str(args.max_mlp_ratio),
                "--envelope-beta",
                str(args.envelope_beta),
                "--data",
                *[str(d) for d in args.data],
            ]
            if args.eval_data:
                cmd.extend(["--eval-data", str(args.eval_data)])
            if args.resume:
                cmd.extend(["--resume", str(args.resume)])
            if args.init_weights:
                cmd.extend(["--init-weights", str(args.init_weights)])

            p = subprocess.Popen(cmd, env=env)
            job.assign(p)
            procs.append(p)

        while True:
            codes = [p.poll() for p in procs]
            if any(c not in (None, 0) for c in codes):
                raise RuntimeError(f"A replica worker failed with exit codes: {codes}")
            if all(c == 0 for c in codes):
                break
            time.sleep(0.5)
    finally:
        job.close()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if sys.platform == "win32":
                    subprocess.run(["taskkill.exe", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                else:
                    p.kill()
        try:
            shm.close()
            shm.unlink()
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-offload 2-Replica Windows ROCm SFT for unified MoSV Story Expert")
    ap.add_argument("--data", nargs="+", required=True, help="JSONL files with prompt + reference")
    ap.add_argument("--eval-data", type=str, default="", help="Held-out JSONL for eval loss")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-dir", type=str, default=str(DEFAULT_BASE_DIR))
    ap.add_argument("--gpus", type=str, default="0,1", help="Physical GPU IDs (0=secondary 15.5GiB, 1=display 13.5GiB)")
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--layers", type=str, default=",".join(map(str, LAYERS)), help="Comma-separated steer layer indices (e.g. 17,21,32)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=26624, help="Supports full 25,151-tok max example intact")
    ap.add_argument("--vram-cap-gpu0", type=float, default=13.6, help="Hard VRAM cap GiB on physical GPU 0 (keeps reserved below WDDM eviction cliff)")
    ap.add_argument("--vram-cap-gpu1", type=float, default=13.2, help="Hard VRAM cap GiB on physical GPU 1 (main display, below WDDM eviction cliff)")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--keep-last-steps", type=int, default=2, help="Keep only the latest N intermediate step checkpoints (0=keep all)")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--init-weights", type=str, default="", help="Initialize expert weights from a prior SFT checkpoint at step=0 with fresh optimizer")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kl-beta", type=float, default=0.0, help="Optional KL(p_steered || p_base) anchor weight (recommended 0.05 to preserve Base instruct identity)")
    ap.add_argument("--down-scale", type=float, default=0.0, help="Optional override for Steer DOWN_SCALE (0 = use experts_qwen3.DOWN_SCALE default 0.06)")
    ap.add_argument("--max-mlp-ratio", type=float, default=0.08, help="Runtime ||Expert(x)|| / ||Base MLP(x)|| envelope ceiling enforced via post-step project_envelope_()")
    ap.add_argument("--envelope-beta", type=float, default=0.0, help="Deprecated no-op kept for CLI backwards compatibility (envelope is enforced via hard post-step project_envelope_())")

    # Internal worker flags
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--shm-name", type=str, default="")
    ap.add_argument("--sync-port", type=int, default=0)
    args = ap.parse_args()

    if args.worker:
        run_worker(args)
    else:
        run_supervisor(args)


if __name__ == "__main__":
    main()
