"""Regression tests for Zero-Offload 26K-Token 2-Replica SFT (`mosv/sft_experts.py`, `F-17`, `F-18`)."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mosv import eval_novel_v5
from mosv.experts_qwen3 import Steer
from mosv.sft_experts import (
    BatchPrefetcher,
    DiskTokenDataset,
    _TiledFrozenMLP,
    load_expert_weights_,
    partition_batch_lpt,
    save_checkpoint,
    streaming_lm_head_ce_backward,
    streaming_lm_head_ce_eval,
)


def test_streaming_lm_head_ce_matches_full_backward_and_eval():
    torch.manual_seed(7)
    T, D, V = 300, 64, 512
    lm_w = torch.randn(V, D, dtype=torch.bfloat16)
    labels = torch.randint(0, V, (1, T), dtype=torch.long)
    labels[0, :75] = -100  # prompt masked out

    h_ref = torch.randn(1, T, D, dtype=torch.bfloat16, requires_grad=True)
    h_stream = h_ref.detach().clone().requires_grad_(True)

    # Full unchunked reference
    logits_ref = F.linear(h_ref[0, :-1, :], lm_w).float()
    loss_ref = F.cross_entropy(logits_ref, labels[0, 1:], ignore_index=-100, reduction="sum")
    loss_ref.backward()

    # Streaming chunked backward & eval
    loss_val, n_valid = streaming_lm_head_ce_backward(h_stream, lm_w, labels, chunk_size=37)
    eval_val, eval_valid = streaming_lm_head_ce_eval(h_ref.detach(), lm_w, labels, chunk_size=53)

    assert n_valid == T - 75
    assert eval_valid == n_valid
    assert abs(loss_val - float(loss_ref.item())) < 1e-2
    assert abs(eval_val - loss_val) < 1e-2
    assert torch.equal(h_stream.grad, h_ref.grad)


def test_tiled_frozen_mlp_matches_untiled_swiglu():
    torch.manual_seed(11)
    T, D, FF = 500, 32, 96
    gw = torch.randn(FF, D, dtype=torch.float32)
    uw = torch.randn(FF, D, dtype=torch.float32)
    dw = torch.randn(D, FF, dtype=torch.float32)

    x_ref = torch.randn(1, T, D, dtype=torch.float32, requires_grad=True)
    x_tiled = x_ref.detach().clone().requires_grad_(True)

    y_ref = F.linear(F.silu(F.linear(x_ref, gw)) * F.linear(x_ref, uw), dw)
    y_tiled = _TiledFrozenMLP.apply(x_tiled, gw, uw, dw, 128)
    assert torch.allclose(y_tiled, y_ref, atol=1e-5)

    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)
    y_tiled.backward(g_out)
    assert torch.allclose(x_tiled.grad, x_ref.grad, atol=1e-5)


def test_steer_force_expert_routes_100_percent_without_router():
    class _DummyModel(nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module() for _ in range(28)])
            for lyr in self.model.layers:
                lyr.mlp = nn.Linear(width, width, bias=False)

    torch.manual_seed(19)
    width = 32
    m = _DummyModel(width)
    steer = Steer(["none", "story"], width=width, device="cpu", ff=16, seed=3, layers=(9, 18, 27), force_expert=1)
    with torch.no_grad():
        for e in steer.experts.values():
            e["down"].normal_(0.0, 0.05)
    steer.attach(m)

    x = torch.randn(2, 10, width)
    base_y = m.model.layers[9].mlp.weight @ x[0, 0]
    out_y = m.model.layers[9].mlp(x)
    assert not torch.allclose(out_y[0, 0], base_y)
    shares = steer.routed_share()
    assert shares[9] == {"none": 0.0, "story": 1.0}


def test_disk_token_dataset_prefetcher_and_lpt_partition(tmp_path: Path):
    seqs = [
        (np.arange(10, 410, dtype=np.int32), 100),      # 400 tok
        (np.arange(0, 22000, dtype=np.int32), 2000),    # 22,000 tok (>20,480 outlier -> Rank 0)
        (np.arange(5, 8005, dtype=np.int32), 1000),     # 8,000 tok
        (np.arange(1, 9001, dtype=np.int32), 1200),     # 9,000 tok
    ]
    bin_path = tmp_path / "test.tokens.bin"
    idx_rows = []
    off = 0
    with bin_path.open("wb") as f:
        for arr, plen in seqs:
            f.write(arr.tobytes())
            idx_rows.append((off, int(arr.shape[0]), plen))
            off += int(arr.shape[0])
    ds = DiskTokenDataset(bin_path, np.asarray(idx_rows, dtype=np.int64))
    assert len(ds) == 4
    assert ds.max_seq_len() == 22000

    ids, lbl, slen, tlen = ds.get_tensors(0)
    assert slen == 400 and tlen == 300
    assert (lbl[0, :100] == -100).all()
    assert (lbl[0, 100:] != -100).all()

    bins = partition_batch_lpt(ds, [0, 1, 2, 3], world_size=2, rank0_prefer_above=20480)
    assert 1 in bins[0]  # 22k outlier pinned to Rank 0
    assert sorted(bins[0] + bins[1]) == [0, 1, 2, 3]

    pf = BatchPrefetcher(ds, [bins[0], bins[1]], prefetch_batches=2)
    try:
        b0 = pf.next_batch()
        b1 = pf.next_batch()
        b2 = pf.next_batch()
        assert len(b0) == len(bins[0])
        assert len(b1) == len(bins[1])
        assert b2 is None
    finally:
        pf.close()


def test_init_weights_and_keep_last_steps_pruning(tmp_path: Path):
    s_src = Steer(["none", "story"], width=32, device="cpu", ff=16, seed=1, force_expert=1)
    with torch.no_grad():
        for lyr in s_src.layers:
            s_src.experts[lyr]["down"].fill_(0.125)
    opt = torch.optim.AdamW(s_src.parameters(), lr=1e-4)

    for step in (25, 50, 75, 100):
        save_checkpoint(
            tmp_path / f"steer_sft_step_{step:04d}.pt",
            s_src,
            opt,
            step=step,
            epoch=1,
            best_eval=2.7,
            meta={},
            keep_last_steps=2,
        )
    remaining = sorted(p.name for p in tmp_path.glob("steer_sft_step_*.pt"))
    assert remaining == ["steer_sft_step_0075.pt", "steer_sft_step_0100.pt"]

    s_dst = Steer(["none", "story"], width=32, device="cpu", ff=16, seed=99, force_expert=1)
    assert float(s_dst.experts[9]["down"].detach().abs().max()) == 0.0
    load_expert_weights_(s_dst, tmp_path / "steer_sft_step_0100.pt", "cpu")
    for lyr in s_src.layers:
        for k in ("gate", "up", "down"):
            assert torch.equal(s_dst.experts[lyr][k], s_src.experts[lyr][k])


def test_eval_novel_v5_enforces_vulkan_q8_kv_and_non_thinking_sampling(tmp_path: Path):
    """F-18 guard: hy_v3 long-context generation must use Vulkan + q8_0 KV and Qwen3 non-thinking sampling."""
    s = eval_novel_v5.QWEN3_NON_THINKING_STORY_SAMPLING
    assert s["temperature"] == 0.75
    assert s["repeat_penalty"] == 1.05
    assert s["min_p"] == 0.05
    assert s["dry_multiplier"] == 0.8

    calls = []

    class _DummyProc:
        def terminate(self):
            pass

        def wait(self):
            pass

    def _fake_start(gguf, card, port, slot_ctx, slots, kv, extra, backend):
        calls.append((card, kv, backend, slot_ctx))
        return _DummyProc()

    def _fake_answer(item, port, max_new, sampling, seed, thinking, guide):
        return {"answer": "ok", "tokens": 12, "finish": "stop"}

    prompts = [{"id": "p1", "prompt": "Write ch 1", "max_new": 2000}, {"id": "p2", "prompt": "Write ch 2", "max_new": 2000}]
    with mock.patch.object(eval_novel_v5.llama, "start", side_effect=_fake_start), mock.patch.object(
        eval_novel_v5.llama, "answer", side_effect=_fake_answer
    ):
        got = eval_novel_v5.generate_long(tmp_path / "dummy.gguf", prompts, "{}")

    assert len(got) == 2
    assert len(calls) == 2
    for card, kv, backend, slot_ctx in calls:
        assert card.startswith("Vulkan")
        assert kv == "q8_0"
        assert backend == "vulkan"
        assert slot_ctx == 26624
