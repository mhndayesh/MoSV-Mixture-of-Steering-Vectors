"""NVFP4 W4A16 experts: format, reference math and gradients (CPU; the Triton path is checked on the GPU by colab/probe_g4.py)."""

import torch
import torch.nn.functional as F

from mosv.nvfp4 import (E2M1_VALUES, NVFP4Experts, decode_e4m3, quantize_nvfp4, route, schedule, unpack_nvfp4)


def test_decode_e4m3_matches_torch_float8():
    raw = torch.arange(0, 256, dtype=torch.int32).to(torch.uint8)
    ref = raw.view(torch.float8_e4m3fn).float()
    got = decode_e4m3(raw)
    finite = torch.isfinite(ref)
    assert torch.equal(got[finite], ref[finite])


def test_unpack_low_nibble_first_and_scales():
    # one row, 32 columns: codes 0..15 then 15..0; scales 2 and 0.5; global 3
    codes = torch.tensor(list(range(16)) + list(range(15, -1, -1)), dtype=torch.uint8)
    packed = (codes[0::2] | (codes[1::2] << 4)).reshape(1, 16)
    scale = torch.tensor([[2.0, 0.5]]).to(torch.float8_e4m3fn).view(torch.uint8)
    w = unpack_nvfp4(packed, scale, 3.0, torch.float32)
    lut = torch.tensor(E2M1_VALUES)
    want = torch.cat([lut[codes[:16].long()] * 2.0, lut[codes[16:].long()] * 0.5]) * 3.0
    assert torch.allclose(w[0], want)


def test_quantize_roundtrip_error_like_real_checkpoint():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    p, s, s2 = quantize_nvfp4(w)
    back = unpack_nvfp4(p, s, s2, torch.float32)
    rel = float((back - w).norm() / w.norm())
    assert 0.03 < rel < 0.15, rel  # real RadixArk experts: 0.084-0.086


def test_schedule_covers_every_row_once():
    counts = torch.tensor([0, 5, 130, 64, 1])
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    block_e, row0, n = schedule(counts, starts, int(counts.sum()), bm=64)
    seen = torch.zeros(int(counts.sum()), dtype=torch.long)
    for b in range(n):
        e = int(block_e[b])
        if e < 0:
            continue
        r0 = int(row0[b])
        seen[r0: min(r0 + 64, int(ends[e]))] += 1
    assert torch.all(seen == 1)


def _random_experts(E=8, H=64, I=32, seed=0):
    torch.manual_seed(seed)
    ex = NVFP4Experts(E, H, I, device="cpu", impl="torch")
    dense = []
    for e in range(E):
        gate, up, down = torch.randn(I, H) * 0.05, torch.randn(I, H) * 0.05, torch.randn(H, I) * 0.05
        for name, w in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
            p, s, s2 = quantize_nvfp4(w)
            ex.load_expert(e, name, p, s.view(torch.float8_e4m3fn), s2)
        dense.append(ex.dense(e, torch.float32))
    assert ex.missing() == 0
    return ex, dense


def _dense_moe(x, idx, wts, dense, E):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(idx.shape[1]):
            e = int(idx[t, j])
            if e >= E:
                continue
            gu, dn = dense[e]
            g, u = (x[t] @ gu.T).chunk(2)
            out[t] = out[t] + wts[t, j] * ((F.silu(g) * u) @ dn.T)
    return out


def test_experts_forward_and_input_grad_match_dense():
    E, H, I, T, K = 8, 64, 32, 20, 2
    ex, dense = _random_experts(E, H, I)
    torch.manual_seed(1)
    x = torch.randn(T, H, requires_grad=True)
    idx = torch.randint(0, E, (T, K))
    idx[3, 1] = E  # HF padding slot must be ignored
    wts = torch.softmax(torch.randn(T, K), -1)
    y = ex(x, idx, wts)
    x2 = x.detach().clone().requires_grad_(True)
    y_ref = _dense_moe(x2, idx, wts, dense, E)
    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-4)
    g = torch.randn_like(y)
    (y * g).sum().backward()
    (y_ref * g).sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-5, rtol=1e-4)


def test_route_sorts_by_expert():
    idx = torch.tensor([[2, 0], [1, 2], [0, 0]])
    w = torch.ones(3, 2)
    token_idx, _, sorted_e, starts, ends, counts = route(idx, w, 3)
    assert sorted_e.tolist() == sorted(sorted_e.tolist())
    assert counts.tolist() == [3, 1, 2]
    assert torch.equal(ends - starts, counts)
