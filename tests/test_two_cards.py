"""Two-card training, tested without cards: the split plan, the hand-off and its gradient, the clipping.

Run (ai-training-rocm-windows venv, repo root):  python -m pytest tests/test_two_cards.py -q      (no GPU)
"""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from mosv import two_cards


def tiny():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=99, hidden_size=32, intermediate_size=48, num_hidden_layers=5,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True))


def test_every_layer_gets_one_card_and_the_rest_stays_on_the_first():
    assert [two_cards.cut_at(36, s) for s in (0.6, 0.0, 1.0)] == [22, 1, 35]
    model = tiny()
    place = two_cards.device_map(model, model.model.layers, 3)
    assert [place[f"model.layers.{i}"] for i in range(5)] == ["cuda:0"] * 3 + ["cuda:1"] * 2
    assert all(card == "cuda:0" for name, card in place.items() if ".layers." not in name)
    for name, _ in model.named_parameters():  # every weight is covered by exactly one entry
        assert sum(name == p or name.startswith(p + ".") for p in place) == 1, name


def test_the_hand_off_changes_no_number_and_no_gradient(monkeypatch):
    moves = []
    real = two_cards.Across.apply
    monkeypatch.setattr(two_cards.Mover, "__call__", lambda self, v, d: forced(v, d))

    def forced(value, device):  # on one CPU nothing would move: force every tensor through the hand-off
        if isinstance(value, torch.Tensor):
            moves.append(1)
            return real(value, torch.device("cpu")) if value.requires_grad else value.clone()
        if isinstance(value, (tuple, list)):
            return type(value)(forced(v, device) for v in value)
        return {k: forced(v, device) for k, v in value.items()} if isinstance(value, dict) else value

    ids = torch.randint(0, 99, (2, 17))
    def run(split):
        model = tiny()
        if split:
            two_cards.connect(model.model.layers, ["cpu"] * 5)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        loss = model(ids, labels=ids, use_cache=False).loss
        loss.backward()
        return float(loss), [p.grad.clone() for p in model.parameters()]

    loss, grads = run(False)
    split_loss, split_grads = run(True)
    assert moves and split_loss == loss and all(torch.equal(a, b) for a, b in zip(grads, split_grads))


def test_masks_are_copied_once_and_gradients_flow_through_moves():
    move = two_cards.Mover()
    x = torch.ones(3)
    meta = move(x, "meta")
    assert meta.device.type == "meta" and move((x, {"a": x}, None), "meta")[1]["a"] is meta
    y = torch.ones(3, requires_grad=True)
    (two_cards.Across.apply(y, torch.device("cpu")) * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    assert y.grad.tolist() == [1.0, 2.0, 3.0]


def test_clipping_equals_the_ready_made_one():
    make = lambda: [torch.ones(4, requires_grad=True), torch.ones(2, 3, requires_grad=True)]  # noqa: E731
    for scale in (0.01, 50.0):
        a, b = make(), make()
        for ps in (a, b):
            for i, p in enumerate(ps):
                p.grad = torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape) * scale * (i + 1)
        two_cards.clip(a, 1.0)
        torch.nn.utils.clip_grad_norm_(b, 1.0)
        assert all(torch.allclose(x.grad, y.grad) for x, y in zip(a, b))


def test_experts_stay_trainable_after_being_placed():
    from mosv.experts_qwen3 import Steer
    steer = Steer(["none", "a"], 32, "cpu", ff=4)
    layers = [torch.nn.Linear(2, 2) for _ in range(30)]
    two_cards.place_steer(steer, layers)
    assert all(p.is_leaf and p.requires_grad for p in steer.parameters())


def test_wsl_is_refused(monkeypatch):
    monkeypatch.setattr("platform.release", lambda: "6.18.58.1-microsoft-standard-WSL2")
    with pytest.raises(SystemExit, match="WSL"):
        two_cards.refuse_wsl()
