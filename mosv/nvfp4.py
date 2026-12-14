"""Frozen NVFP4 MoE experts that train: W4A16 grouped GEMMs (forward + input-gradient) for Blackwell sm_120 and any CUDA GPU.

Checkpoint layout (NVIDIA ModelOpt, e.g. RadixArk/Qwen4-35B-A3B-NVFP4), per expert and projection:
    weight          uint8   [out, in/2]   two E2M1 codes per byte, LOW nibble = even column
    weight_scale    fp8e4m3 [out, in/16]  one scale per 16 consecutive input columns
    weight_scale_2  fp32    []            global scale
    W[o, i] = E2M1[code(o, i)] * weight_scale[o, i // 16] * weight_scale_2
Verified 2026-12-13 against Qwen/Qwen4-35B-A3B BF16 (layer 12, experts 0 and 37): 8.4-8.6 % relative error with the
low-nibble-first order, 141 % with the other order (scratch/check_nvfp4_format.py).

Why W4A16 and not native FP4 math: on sm_120 the native FP4 grouped-GEMM MoE kernels are still unreliable, and every
inference kernel is forward-only. Here the weights stay 4-bit in VRAM (~0.56 byte per weight) and are unpacked to bf16
tiles in registers inside a Triton kernel; the math runs on bf16 tensor cores with fp32 accumulation.

The base is frozen, so the backward pass needs only dX = dY @ W (no dW). Weight-only quantization means the same packed
tensor serves both directions: the forward reduces over `in`, the backward over `out`, both read tiles of the same layout.
The forward saves nothing for the backward (dX does not depend on X).

Implementations (NVFP4Experts.impl):
    "triton"  fused unpack + grouped GEMM, no host syncs (default on CUDA)
    "torch"   per-expert unpack + matmul loop; reference for tests and CPU
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
GROUP = 16  # NVFP4 block size along the input dimension

try:  # Triton is optional: CPU tests and the "torch" path work without it.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


# ---------------------------------------------------------------------------
# Reference unpack / quantize (torch; CPU or GPU)
# ---------------------------------------------------------------------------

def decode_e4m3(u8: torch.Tensor) -> torch.Tensor:
    """fp8 e4m3fn bytes -> float32, exactly (portable: no float8 dtype support needed)."""
    b = u8.to(torch.int32)
    exp = (b >> 3) & 15
    man = (b & 7).to(torch.float32)
    sign = torch.where((b >> 7) & 1 == 1, -1.0, 1.0)
    normal = (1.0 + man / 8.0) * torch.exp2(exp.to(torch.float32) - 7.0)
    sub = man * (2.0 ** -9)
    return sign * torch.where(exp == 0, sub, normal)


def as_u8(t: torch.Tensor) -> torch.Tensor:
    """View any 1-byte tensor (uint8 or float8) as uint8 without copying."""
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def unpack_nvfp4(packed: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor | float, dtype=torch.bfloat16) -> torch.Tensor:
    """[..., out, in/2] uint8 + [..., out, in/16] fp8 + global/per-row scale2 -> [..., out, in] `dtype`.

    `scale2` may be a scalar, a [...] tensor (one per matrix) or a [..., out] tensor (one per row)."""
    packed, scale = as_u8(packed), as_u8(scale)
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()  # low nibble first
    vals = lut[codes]
    s = decode_e4m3(scale)
    vals = (vals.unflatten(-1, (-1, GROUP)) * s.unsqueeze(-1)).flatten(-2)
    s2 = torch.as_tensor(scale2, dtype=torch.float32, device=packed.device)
    if s2.dim() == vals.dim() - 1:  # per row
        s2 = s2.unsqueeze(-1)
    elif s2.dim() > 0:  # per matrix
        s2 = s2.reshape(*s2.shape, 1, 1)
    return (vals * s2).to(dtype)


def quantize_nvfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference NVFP4 quantizer (round-to-nearest), for tests: [out, in] float -> (uint8 [out, in/2], fp8-bytes [out, in/16], fp32 [])."""
    w = w.float()
    out_f, in_f = w.shape
    assert in_f % GROUP == 0
    blocks = w.reshape(out_f, in_f // GROUP, GROUP)
    amax = blocks.abs().amax(-1).clamp_min(1e-12)
    scale2 = (amax.max() / (6.0 * 448.0)).clamp_min(1e-12)
    s_fp8 = (amax / 6.0 / scale2).clamp(max=448.0).to(torch.float8_e4m3fn)
    s = s_fp8.float() * scale2
    x = blocks / s.unsqueeze(-1).clamp_min(1e-30)
    lut = torch.tensor(E2M1_VALUES[:8], device=w.device)
    mag = (x.abs().unsqueeze(-1) - lut).abs().argmin(-1)  # nearest magnitude code 0..7
    codes = (mag + torch.where(x < 0, 8, 0)).to(torch.uint8).reshape(out_f, in_f)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), s_fp8.view(torch.uint8).contiguous(), scale2.reshape(())


# ---------------------------------------------------------------------------
# Routing metadata (shared by both implementations; GPU ops only, no host sync)
# ---------------------------------------------------------------------------

def route(top_k_index: torch.Tensor, top_k_weights: torch.Tensor, num_experts: int):
    """Sort the (token, slot) assignments by expert. Returns token ids, weights, expert ids (all sorted) and per-expert
    [start, end) offsets. Assignments with index >= num_experts (HF padding) get weight 0 and go to the last expert."""
    t, k = top_k_index.shape
    flat_e = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1)
    valid = flat_e < num_experts
    flat_w = torch.where(valid, flat_w, torch.zeros_like(flat_w))
    flat_e = torch.where(valid, flat_e, torch.full_like(flat_e, num_experts - 1))
    sorted_e, order = torch.sort(flat_e, stable=True)
    token_idx = order // k
    # scatter_add instead of bincount: CUDA bincount syncs with the host to size its output.
    counts = torch.zeros(num_experts, dtype=torch.long, device=flat_e.device).scatter_add_(0, sorted_e, torch.ones_like(sorted_e))
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    return token_idx, flat_w[order], sorted_e, starts, ends, counts


# ---------------------------------------------------------------------------
# Triton W4A16 grouped GEMMs
# ---------------------------------------------------------------------------

if HAVE_TRITON:

    @triton.jit
    def _e2m1(code):
        """4-bit E2M1 code (int32) -> float32."""
        sign = (code >> 3) & 1
        e = (code >> 1) & 3
        m = (code & 1).to(tl.float32)
        mag = tl.where(e == 0, m * 0.5, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
        return tl.where(sign == 1, -mag, mag)

    @triton.jit
    def _e4m3(u8):
        """fp8 e4m3fn byte (int32) -> float32 (scales are positive)."""
        exp = (u8 >> 3) & 15
        man = (u8 & 7).to(tl.float32)
        normal = (1.0 + man * 0.125) * tl.exp2((exp - 7).to(tl.float32))
        return tl.where(exp == 0, man * 0.001953125, normal)

    @triton.jit
    def _load_w_tile(W, S, e, offs_n, mask_n, k0, stride_we, stride_wn, stride_se, stride_sn,
                     BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """Unpack W[e, offs_n, k0:k0+BLOCK_K] to float32 [BLOCK_N, BLOCK_K] (without the per-row global scale)."""
        offs_kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        wb = tl.load(W + e * stride_we + offs_n[:, None] * stride_wn + offs_kb[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        w = tl.join(_e2m1(wb & 15), _e2m1(wb >> 4))  # [BN, BK/2, 2]: low nibble = even column
        w = tl.reshape(w, (BLOCK_N, BLOCK_K))
        offs_ks = k0 // 16 + tl.arange(0, BLOCK_K // 16)
        sb = tl.load(S + e * stride_se + offs_n[:, None] * stride_sn + offs_ks[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        s = _e4m3(sb)  # [BN, BK/16]
        w = tl.reshape(tl.reshape(w, (BLOCK_N, BLOCK_K // 16, 16)) * s[:, :, None], (BLOCK_N, BLOCK_K))
        return w

    def _configs():
        out = []
        for bm, bn, bk, w, s in ((64, 128, 64, 4, 3), (64, 128, 128, 8, 3), (128, 128, 64, 8, 3), (64, 64, 128, 4, 4),
                                 (32, 128, 128, 4, 3), (128, 64, 64, 4, 4), (64, 256, 64, 8, 3)):
            out.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s))
        return out

    def _prune(configs, named_args, **kwargs):
        # BLOCK_M is fixed by the routing schedule (passed as META via the bm argument).
        bm = named_args["SCHED_BM"]
        k = named_args["K"]
        keep = [c for c in configs if c.kwargs["BLOCK_M"] == bm and k % c.kwargs["BLOCK_K"] == 0]
        return keep or [c for c in configs if c.kwargs["BLOCK_M"] == bm][:1]

    @triton.autotune(configs=_configs(), key=["N", "K", "SCHED_BM"], prune_configs_by={"early_config_prune": _prune})
    @triton.jit
    def _fwd_kernel(X, W, S, S2, Y, block_e, block_row0, seg_end,
                    N, K, SCHED_BM,
                    stride_xm, stride_ym, stride_we, stride_wn, stride_se, stride_sn, stride_s2e,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """Y[rows of expert e] = X[rows] @ W_e^T   (X, Y sorted by expert)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        e = tl.load(block_e + pid_m)
        if e < 0:
            return
        row0 = tl.load(block_row0 + pid_m)
        row_end = tl.load(seg_end + e)
        offs_m = row0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            w = _load_w_tile(W, S, e, offs_n, mask_n, k0, stride_we, stride_wn, stride_se, stride_sn, BLOCK_N, BLOCK_K)
            acc += tl.dot(x, tl.trans(w.to(x.dtype)))
        s2 = tl.load(S2 + e * stride_s2e + offs_n, mask=mask_n, other=0.0)
        acc = acc * s2[None, :]
        tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.autotune(configs=_configs(), key=["N", "K", "SCHED_BM"], prune_configs_by={"early_config_prune": _prune})
    @triton.jit
    def _dgrad_kernel(DY, W, S, S2, DX, block_e, block_row0, seg_end,
                      N, K, SCHED_BM,
                      stride_dym, stride_dxm, stride_we, stride_wn, stride_se, stride_sn, stride_s2e,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """DX[rows of expert e] = DY[rows] @ W_e   (reduction over N = the weight's output rows)."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        e = tl.load(block_e + pid_m)
        if e < 0:
            return
        row0 = tl.load(block_row0 + pid_m)
        row_end = tl.load(seg_end + e)
        offs_m = row0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        k0 = pid_k * BLOCK_K
        offs_k = k0 + tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            dy = tl.load(DY + offs_m[:, None] * stride_dym + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            w = _load_w_tile(W, S, e, offs_n, mask_n, k0, stride_we, stride_wn, stride_se, stride_sn, BLOCK_N, BLOCK_K)
            s2 = tl.load(S2 + e * stride_s2e + offs_n, mask=mask_n, other=0.0)
            w = w * s2[:, None]
            acc += tl.dot(dy, w.to(dy.dtype))
        tl.store(DX + offs_m[:, None] * stride_dxm + offs_k[None, :], acc.to(DX.dtype.element_ty), mask=mask_m[:, None])


SCHED_BM = 64  # rows per program; experts get ~T*8/256 rows each, so 64 keeps padding waste low


def pick_sched_bm(total_rows: int, num_experts: int) -> int:
    """Use 128-row tiles when experts are well-populated (halves weight reads on 8K-26K sequences), else 64."""
    return 128 if (total_rows >= num_experts * 128) else 64


def schedule(counts: torch.Tensor, starts: torch.Tensor, total_rows: int, bm: int = SCHED_BM):
    """Map program ids to (expert, first row) without a host sync. Grid size is a static upper bound; extra programs
    get expert -1 and exit."""
    e_n = counts.numel()
    blocks = (counts + bm - 1) // bm
    cum = torch.cumsum(blocks, 0)
    max_blocks = (total_rows + bm - 1) // bm + e_n
    b = torch.arange(max_blocks, device=counts.device)
    e = torch.searchsorted(cum, b, right=True)
    valid = e < e_n
    e_c = e.clamp(max=e_n - 1)
    first_block = cum[e_c] - blocks[e_c]
    row0 = starts[e_c] + (b - first_block) * bm
    block_e = torch.where(valid, e_c, torch.full_like(e_c, -1)).to(torch.int32)
    return block_e, row0.to(torch.int32), max_blocks


class GroupedNVFP4Weight:
    """One projection of all experts of a layer: packed [E, N, K/2], scales [E, N, K/16] (fp8 bytes), s2 [E, N] fp32."""

    def __init__(self, w: torch.Tensor, s: torch.Tensor, s2: torch.Tensor):
        self.w, self.s, self.s2 = w, s, s2
        self.E, self.N = w.shape[0], w.shape[1]
        self.K = w.shape[2] * 2

    def dense(self, e: int, dtype=torch.bfloat16) -> torch.Tensor:
        return unpack_nvfp4(self.w[e], self.s[e], self.s2[e], dtype)


def _launch_fwd(x, gw: GroupedNVFP4Weight, sched, ends_i32):
    block_e, row0, max_blocks, bm = sched
    y = torch.empty(x.shape[0], gw.N, device=x.device, dtype=x.dtype)
    if x.shape[0] == 0:
        return y
    grid = lambda meta: (max_blocks, triton.cdiv(gw.N, meta["BLOCK_N"]))  # noqa: E731
    _fwd_kernel[grid](x, gw.w, gw.s, gw.s2, y, block_e, row0, ends_i32,
                      gw.N, gw.K, bm,
                      x.stride(0), y.stride(0), gw.w.stride(0), gw.w.stride(1), gw.s.stride(0), gw.s.stride(1), gw.s2.stride(0))
    return y


def _launch_dgrad(dy, gw: GroupedNVFP4Weight, sched, ends_i32):
    block_e, row0, max_blocks, bm = sched
    dx = torch.empty(dy.shape[0], gw.K, device=dy.device, dtype=dy.dtype)
    if dy.shape[0] == 0:
        return dx
    grid = lambda meta: (max_blocks, triton.cdiv(gw.K, meta["BLOCK_K"]))  # noqa: E731
    _dgrad_kernel[grid](dy, gw.w, gw.s, gw.s2, dx, block_e, row0, ends_i32,
                        gw.N, gw.K, bm,
                        dy.stride(0), dx.stride(0), gw.w.stride(0), gw.w.stride(1), gw.s.stride(0), gw.s.stride(1), gw.s2.stride(0))
    return dx


class _GroupedLinearTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gw, sched, ends):
        x = x.contiguous()
        ctx.gw, ctx.sched, ctx.ends = gw, sched, ends
        return _launch_fwd(x, gw, sched, ends)

    @staticmethod
    def backward(ctx, dy):
        return _launch_dgrad(dy.contiguous(), ctx.gw, ctx.sched, ctx.ends), None, None, None


def _grouped_linear_torch(x, gw: GroupedNVFP4Weight, starts, ends):
    """Reference: unpack each used expert and matmul. Differentiable w.r.t. x through autograd."""
    outs = []
    st, en = starts.tolist(), ends.tolist()
    for e in range(gw.E):
        if en[e] > st[e]:
            outs.append(F.linear(x[st[e]:en[e]], gw.dense(e, x.dtype)))
    if not outs:
        return x.new_zeros(0, gw.N)
    return torch.cat(outs, 0)


# ---------------------------------------------------------------------------
# Drop-in replacement for HF Qwen4MoeTextExperts (same forward signature)
# ---------------------------------------------------------------------------

class NVFP4Experts(nn.Module):
    """All routed experts of one MoE layer, kept NVFP4-packed. forward(hidden [T,H], top_k_index [T,k], top_k_weights [T,k]) -> [T,H].

    gate and up are fused into one [E, 2I, H] projection (rows 0..I-1 = gate, I..2I-1 = up), matching HF's gate_up_proj."""

    def __init__(self, num_experts: int, hidden: int, inter: int, device="cpu", impl: str | None = None, act=F.silu):
        super().__init__()
        self.num_experts, self.hidden, self.inter = num_experts, hidden, inter
        self.impl = impl or ("triton" if (HAVE_TRITON and torch.device(device).type == "cuda") else "torch")
        self.act = act
        u8 = dict(dtype=torch.uint8, device=device)
        self.register_buffer("gu_w", torch.zeros(num_experts, 2 * inter, hidden // 2, **u8), persistent=False)
        self.register_buffer("gu_s", torch.zeros(num_experts, 2 * inter, hidden // GROUP, **u8), persistent=False)
        self.register_buffer("gu_s2", torch.zeros(num_experts, 2 * inter, dtype=torch.float32, device=device), persistent=False)
        self.register_buffer("dn_w", torch.zeros(num_experts, hidden, inter // 2, **u8), persistent=False)
        self.register_buffer("dn_s", torch.zeros(num_experts, hidden, inter // GROUP, **u8), persistent=False)
        self.register_buffer("dn_s2", torch.zeros(num_experts, hidden, dtype=torch.float32, device=device), persistent=False)
        self.loaded = torch.zeros(num_experts, 3, dtype=torch.bool)  # CPU bookkeeping: gate, up, down

    PROJ = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}

    @torch.no_grad()
    def load_expert(self, e: int, proj: str, weight: torch.Tensor, weight_scale: torch.Tensor, weight_scale_2: torch.Tensor) -> None:
        """Copy one checkpoint tensor triple (ModelOpt names) into place."""
        w, s, s2 = as_u8(weight), as_u8(weight_scale), float(weight_scale_2.float().reshape(-1)[0])
        i = self.inter
        if proj == "gate_proj":
            rows = slice(0, i)
            pw, ps, ps2 = self.gu_w[e, rows], self.gu_s[e, rows], self.gu_s2[e, rows]
        elif proj == "up_proj":
            rows = slice(i, 2 * i)
            pw, ps, ps2 = self.gu_w[e, rows], self.gu_s[e, rows], self.gu_s2[e, rows]
        elif proj == "down_proj":
            pw, ps, ps2 = self.dn_w[e], self.dn_s[e], self.dn_s2[e]
        else:
            raise KeyError(proj)
        pw.copy_(w)
        ps.copy_(s)
        ps2.fill_(s2)
        self.loaded[e, self.PROJ[proj]] = True

    def missing(self) -> int:
        return int((~self.loaded).sum())

    def weights(self):
        return (GroupedNVFP4Weight(self.gu_w, self.gu_s, self.gu_s2), GroupedNVFP4Weight(self.dn_w, self.dn_s, self.dn_s2))

    def dense(self, e: int, dtype=torch.bfloat16):
        """(gate_up [2I, H], down [H, I]) of expert e in `dtype` (tests, bf16 baselines)."""
        gu, dn = self.weights()
        return gu.dense(e, dtype), dn.dense(e, dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        gu, dn = self.weights()
        token_idx, w_sorted, _, starts, ends, counts = route(top_k_index, top_k_weights, self.num_experts)
        x = hidden_states[token_idx]  # [T*k, H], sorted by expert
        if self.impl == "triton":
            bm = pick_sched_bm(x.shape[0], self.num_experts)
            sched = (*schedule(counts, starts, x.shape[0], bm=bm), bm)
            ends_i32 = ends.to(torch.int32)
            h = _GroupedLinearTriton.apply(x, gu, sched, ends_i32)
        else:
            h = _grouped_linear_torch(x, gu, starts, ends)
        g, u = h.split(self.inter, dim=-1)
        a = self.act(g) * u
        if self.impl == "triton":
            y = _GroupedLinearTriton.apply(a, dn, sched, ends_i32)
        else:
            y = _grouped_linear_torch(a, dn, starts, ends)
        y = y * w_sorted.unsqueeze(-1).to(y.dtype)
        out = torch.zeros_like(hidden_states)
        return out.index_add(0, token_idx, y.to(out.dtype))

    def extra_repr(self) -> str:
        return f"experts={self.num_experts}, hidden={self.hidden}, inter={self.inter}, impl={self.impl}, nvfp4 W4A16"
