"""Tests for the model switch (v6_0_1/model.py: Gemma 4 12B by default, Qwen3-4B with MOSV_MODEL=qwen4b) and the
Qwen3 expert layout. Run (ai-training-rocm-windows venv, repo root): python -m pytest test_model_switch.py -q  (CPU only).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent


def test_the_default_model_is_still_gemma_with_the_shipped_locations():
    from v6_0_1 import files
    from v6_0_1.model import TARGET, TARGETS

    assert TARGET is TARGETS["gemma"] and TARGET.four_bit and TARGET.layers == (12, 24, 36) and TARGET.stop == "<turn|>"
    assert files.DATA == ROOT / "data_review" / "v6_0_1" and files.RUNS == ROOT / "checkpoints" / "v6_0_1"
    assert files.GGUF_DIR == Path("C:/llm/models/gemma4-12b/v6_0_1") and files.TAG == "v6_0_1"
    assert TARGET.slots == (13, 16)


def test_mosv_model_selects_qwen_before_any_stage_is_imported():
    code = "from v6_0_1 import answers, files, model, train; "            "print(model.TARGET.name, files.TAG, files.DATA.name, answers.SLOTS, train.STOP)"
    env = {**os.environ, "MOSV_MODEL": "qwen4b"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env=env)
    assert out.stdout.split() == ["qwen4b", "qwen4b", "qwen4b", "(24,", "32)", "<|im_end|>"], out.stderr[-600:]


def test_an_unknown_model_name_is_refused():
    from v6_0_1.model import pick

    with pytest.raises(SystemExit):
        pick("llama")


class Block(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = torch.nn.Linear(width, width)


class Toy:
    """Just enough of a Qwen3 model for Steer.attach: model.model.layers[l].mlp."""

    def __init__(self, width, n=28):
        self.model = type("Core", (), {})()
        self.model.layers = [Block(width) for _ in range(n)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen_expert_leaves_the_model_alone_until_trained_then_adds_only_where_routed(dtype):
    from v5.steer import LAYERS, Steer

    width, steer, toy = 16, None, Toy(16)
    steer = Steer(["none", "story"], width, "cpu", ff=8)
    steer.attach(toy)
    mlp = toy.model.layers[LAYERS[0]].mlp.to(dtype)
    torch.manual_seed(0)
    x = torch.randn(2, 5, width)
    x[..., 0] += torch.where(x.sum(-1) >= 0, 2.0, -2.0)  # no token sits near the routing edge (bf16 rounding flipped one)
    x = x.to(dtype)
    plain = torch.nn.functional.linear(x, mlp.weight, mlp.bias)
    steer.gate[LAYERS[0]][1] = 1.0                       # every token with a positive sum goes to "story"
    assert torch.equal(mlp(x), plain)                    # "down" starts at zero: nothing is added (any number format)
    with torch.no_grad():
        steer.experts[LAYERS[0]]["down"].fill_(0.5)
    changed = (mlp(x) != plain).any(-1)
    assert torch.equal(changed, x.float().sum(-1) > 0)   # only the tokens routed to the expert change
    assert steer.layers == LAYERS and steer.to_moe()["layers"][LAYERS[0]]["down_exps"].shape == (2, width, 8)


def test_strength_reads_the_part_that_starts_at_zero():
    from v5.steer import Steer
    from v6_0_1.model import strength

    steer = Steer(["none", "story"], 16, "cpu", ff=8)
    assert set(strength(steer)) == {"down_per_dim"} and set(strength(steer)["down_per_dim"].values()) == {0.0}


def test_eight_experts_train_apart_and_export_in_order():
    from v5.steer import LAYERS, Steer

    topics = [f"t{i}" for i in range(8)]
    steer, toy = Steer(["none", *topics], 16, "cpu", ff=4), Toy(16)
    steer.attach(toy)
    layer = LAYERS[0]
    steer.gate[layer][:] = torch.eye(9, 16)               # a token whose largest feature is k goes to class k
    with torch.no_grad():
        for k in range(8):
            steer.experts[layer]["down"][k].fill_(k + 1.0)
    x = torch.full((1, 9, 16), 0.1)
    x[0, range(9), range(9)] = 5.0                        # one token for every class
    for k in range(9):
        for p in steer.parameters():
            p.grad = None
        toy.model.layers[layer].mlp(x[:, k:k + 1]).sum().backward()
        moved = [i for i in range(8) if bool(steer.experts[layer]["down"].grad is not None
                                             and steer.experts[layer]["down"].grad[i].any())]
        assert moved == ([] if k == 0 else [k - 1])       # only the routed expert learns from a token
    part = steer.to_moe()["layers"][layer]
    assert part["gate_inp"].shape == (9, 16) and part["down_exps"].shape == (9, 16, 4)
    assert [float(part["down_exps"][i].max()) for i in range(9)] == [float(i) for i in range(9)]
