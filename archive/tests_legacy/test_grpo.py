"""Tests for MoSV v2 writing reward, span weighting, and GRPO helpers (no GPU, no API call)."""

import torch

from mosv.experts_qwen3 import Steer
from mosv.grpo import clipped_surrogate, group_advantages, load_or_project_router, parse_args
from mosv.reward_writing import WEIGHTS, compute_expert_reward, compute_reward, programmatic_penalty, span_token_weights


def test_reward_weights_sum_to_one_and_penalty_subtracts():
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9
    perfect = {k: 10.0 for k in WEIGHTS}
    assert compute_reward(perfect, judge_penalty=0.0, auto_penalty=0.0) == 10.0
    assert compute_reward(perfect, judge_penalty=1.5, auto_penalty=1.0) == 7.5
    assert compute_expert_reward(10.0, 10.0, 10.0, 1.0, 0.5) == 8.5


def test_programmatic_penalty_flags_loops_preambles_and_slop():
    assert programmatic_penalty("Write a story", "", "stop") == 5.0
    assert programmatic_penalty("Write a story", "Sure, here is a story:\nOnce upon a time.", "stop") >= 1.0
    assert programmatic_penalty("Write a story", "Good prose.", "loop") >= 4.0
    slop = "The tension was palpable, a testament to a tapestry of chills down his spine."
    assert programmatic_penalty("Write a story", slop, "stop") > 0.0
    assert programmatic_penalty("Write a story", "A quiet harbor waited under pale winter mist.", "stop") == 0.0


def test_span_token_weights_targets_good_and_bad_spans():
    text = "He tapped the rusted bolt. The tension was palpable."
    offsets = [(0, 2), (3, 9), (10, 13), (14, 20), (21, 26), (27, 30), (31, 38), (39, 42), (43, 52)]
    w = span_token_weights(
        text,
        offsets,
        base_adv=1.0,
        good_spans=["tapped the rusted bolt"],
        bad_spans=["tension was palpable"],
    )
    assert len(w) == len(offsets)
    assert w[1] > w[0]  # good_span boosted above background
    assert w[-1] < 0.0   # bad_span penalized even when base_adv > 0


def test_group_advantages_zero_mean_unit_std_and_handles_ties():
    adv = group_advantages([2.0, 4.0, 6.0, 8.0])
    assert abs(sum(adv)) < 1e-6
    assert adv[0] < adv[1] < adv[2] < adv[3]
    assert group_advantages([5.0, 5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0, 0.0]


def test_clipped_surrogate_and_router_projection(tmp_path):
    lp_old = torch.tensor([-2.0, -2.0])
    lp_new = torch.tensor([-1.5, -2.5])
    adv = torch.tensor([1.0, -1.0])
    loss = clipped_surrogate(lp_new, lp_old, adv, clip_eps=0.2, kl_beta=0.04, logp_ref=lp_old)
    assert loss.shape == (2,)
    assert torch.isfinite(loss).all()

    r_path = tmp_path / "router.pt"
    torch.save({
        "model": "qwen4b",
        "layers": [9, 18, 27],
        "classes": ["none", "story", "poetry"],
        "gate": {l: torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.0, 4.0]]) for l in (9, 18, 27)},
    }, r_path)
    s = Steer(["none", "prose"], width=2, device="cpu", ff=4)
    load_or_project_router(torch, r_path, s, "qwen4b")
    assert torch.allclose(s.gate[9][0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(s.gate[9][1], torch.tensor([0.0, 3.0]))


def test_grpo_parse_args_and_expert_norm_bounds():
    args = parse_args(["--run", "exp_d", "--prompts", "p.jsonl", "--group-size", "4", "--steps", "20", "--cards", "2"])
    assert args.run == "exp_d" and args.group_size == 4 and args.steps == 20 and args.cards == 2
    s = Steer(["none", "story"], width=32, device="cpu", ff=8)
    with torch.no_grad():
        s.experts[9]["down"].fill_(10.0)
    s.clamp_norms_()
    assert float(s.experts[9]["down"][0].detach().norm()) <= s.down_cap + 1e-4


def test_batched_steer_hook_matches_per_expert_reference_and_dial_zero():
    classes = ["none", "dialogue", "first_person", "third_person_narrative"]
    width, ff = 16, 6
    s = Steer(classes, width=width, device="cpu", ff=ff, seed=7, top_k=1)
    torch.manual_seed(11)
    with torch.no_grad():
        s.gate[9].copy_(torch.randn(len(classes), width))
        s.experts[9]["down"].copy_(torch.randn(len(classes) - 1, width, ff) * 0.1)

    x1 = torch.randn(3, 9, width, requires_grad=True)
    base1 = x1 * 0.5
    hook = s._hook(9)
    out_fast = hook(None, (x1,), base1)
    loss_fast = (out_fast ** 2).sum()
    loss_fast.backward()
    grads_fast = {k: v.grad.detach().clone() for k, v in s.experts[9].items()}
    x1_grad = x1.grad.detach().clone()

    for v in s.experts[9].values():
        v.grad = None
    x2 = x1.detach().clone().requires_grad_(True)
    base2 = x2 * 0.5
    pick = (x2.float() @ s.gate[9].T).argmax(-1)
    extra_ref = torch.zeros_like(base2)
    e = s.experts[9]
    for k in range(1, len(classes)):
        mask = pick == k
        if bool(mask.any()):
            h = x2[mask]
            hid = torch.nn.functional.silu(h @ e["gate"][k - 1].T) * (h @ e["up"][k - 1].T)
            extra_ref = extra_ref.index_put((mask,), hid @ e["down"][k - 1].T)
    out_ref = base2 + extra_ref
    (out_ref ** 2).sum().backward()

    assert torch.allclose(out_fast.detach(), out_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1_grad, x2.grad, atol=1e-5, rtol=1e-5)
    for k in ("gate", "up", "down"):
        assert torch.allclose(grads_fast[k], s.experts[9][k].grad, atol=1e-5, rtol=1e-5)

    # Verify Soft Top-2 (top_k=2 for >=3 classes in GRPO) blends top-2 softmax experts & attenuates against 'none'
    s_top2 = Steer(classes, width=width, device="cpu", ff=ff, seed=7, top_k=2)
    assert s_top2.top_k == 2
    with torch.no_grad():
        s_top2.gate[9].zero_()
        # Token 0: tie between first_person (idx 2) and third_person (idx 3) -> 50/50 blend!
        # Token 1: tie between none (idx 0) and dialogue (idx 1) -> 50% dialogue attenuation!
        s_top2.gate[9][2, 0] = 2.0
        s_top2.gate[9][3, 0] = 2.0
        s_top2.gate[9][0, 1] = 2.0
        s_top2.gate[9][1, 1] = 2.0
        s_top2.experts[9]["down"].copy_(torch.randn(len(classes) - 1, width, ff) * 0.1)
    xt = torch.zeros(1, 2, width)
    xt[0, 0, 0] = 1.0
    xt[0, 1, 1] = 1.0
    out_t2 = s_top2._hook(9)(None, (xt,), torch.zeros_like(xt))
    e2 = s_top2.experts[9]
    exp_fp = (torch.nn.functional.silu(xt[0, 0:1] @ e2["gate"][1].T) * (xt[0, 0:1] @ e2["up"][1].T)) @ e2["down"][1].T
    exp_tp = (torch.nn.functional.silu(xt[0, 0:1] @ e2["gate"][2].T) * (xt[0, 0:1] @ e2["up"][2].T)) @ e2["down"][2].T
    exp_dl = (torch.nn.functional.silu(xt[0, 1:2] @ e2["gate"][0].T) * (xt[0, 1:2] @ e2["up"][0].T)) @ e2["down"][0].T
    assert torch.allclose(out_t2[0, 0:1], 0.5 * exp_fp + 0.5 * exp_tp, atol=1e-5)
    assert torch.allclose(out_t2[0, 1:2], 0.5 * exp_dl, atol=1e-5)

    # dial=0.0 fast-path returns exact base tensor untouched
    s.dial = 0.0
    assert hook(None, (x1.detach(),), base1.detach()) is base1.detach() or torch.equal(
        hook(None, (x1.detach(),), base1.detach()), base1.detach()
    )


def test_fused_target_logprobs_and_gguf_patch_inplace(tmp_path):
    from mosv.core import logits, use_gguf_py
    from mosv.grpo import _target_logprobs

    use_gguf_py()
    import gguf
    import numpy as np
    from mosv import gguf_qwen3

    class _HeadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(12, 37, bias=False)

    torch.manual_seed(23)
    m = _HeadModel()
    targets = torch.randint(0, 37, (19,))
    for sc in (0.0, 30.0):
        h1 = torch.randn(19, 12, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        lp_fast = _target_logprobs(torch, m, h1, targets, sc)
        lp_ref = torch.log_softmax(logits(m, h2, sc), dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        assert torch.allclose(lp_fast, lp_ref, atol=1e-5, rtol=1e-5)
        (lp_fast * torch.linspace(-1.0, 1.0, 19)).sum().backward()
        (lp_ref * torch.linspace(-1.0, 1.0, 19)).sum().backward()
        assert torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)

    # Verify gguf_qwen3.patch_inplace produces 100% byte-for-byte identical output to full gguf_qwen3.build
    src = tmp_path / "mini_qwen3.gguf"
    w = gguf.GGUFWriter(str(src), "qwen3")
    w.add_uint32("qwen3.feed_forward_length", 16)
    base_w = np.ones((16, 8), dtype=np.float16)
    for l in (9, 18, 27):
        for part in ("gate", "up", "down"):
            t_arr = base_w if part != "down" else np.ones((8, 16), dtype=np.float16)
            w.add_tensor(f"blk.{l}.ffn_{part}.weight", t_arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    s1 = Steer(["none", "dialogue", "first_person", "third_person_narrative"], width=8, device="cpu", ff=4, seed=1)
    s2 = Steer(["none", "dialogue", "first_person", "third_person_narrative"], width=8, device="cpu", ff=4, seed=2)
    with torch.no_grad():
        for l in (9, 18, 27):
            s2.gate[l].normal_()
            s2.experts[l]["down"].normal_()

    patched_gguf = tmp_path / "patched.gguf"
    rebuilt_gguf = tmp_path / "rebuilt.gguf"
    gguf_qwen3.build(src, patched_gguf, s1.to_moe())
    assert gguf_qwen3.patch_inplace(patched_gguf, s2.to_moe()) is True
    gguf_qwen3.build(src, rebuilt_gguf, s2.to_moe())
    assert patched_gguf.read_bytes() == rebuilt_gguf.read_bytes()
