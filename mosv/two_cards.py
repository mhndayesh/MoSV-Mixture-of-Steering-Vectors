"""Train a model that is too big for one card: whole layers on each of two cards (train.py --cards 2).

    card A (cuda:0)  embeddings, the first layers, the final norm and the output layer
    card B (cuda:1)  the remaining layers, fewer of them: it is taken to be the card that also drives the display

The text goes A -> B -> A, so the rest of the trainer still sees everything on cuda:0. Every hand-off goes through the
CPU, forward and backward: a direct card-to-card copy can start before the source card has finished (measured: 54 of
1,600 direct copies were wrong; 0 through the CPU). This is a layer split, never tensor parallel. It makes a big model
fit; it is not faster than one card, because the cards work in turns. Refused under WSL, where using both cards at
once froze the test machine.
"""

from __future__ import annotations

from collections import deque

import torch

SHARE_A, SHARE_B = 0.90, 0.75  # memory caps; card B also drives the display
CARDS = ("cuda:0", "cuda:1")


def refuse_wsl() -> None:
    import platform
    if "microsoft" in platform.release().lower():
        raise SystemExit("--cards 2 is refused under WSL: both cards at once froze the test machine (2026-11-26). Run it in native Windows")


def cut_at(layers: int, first_share: float) -> int:
    """How many layers card A gets: at least one on each card."""
    return min(layers - 1, max(1, round(layers * first_share)))


class Across(torch.autograd.Function):
    """Move a tensor to another card through the CPU; its gradient comes back the same way."""

    @staticmethod
    def forward(ctx, x, device):
        ctx.source = x.device
        return x.to("cpu").to(device)

    @staticmethod
    def backward(ctx, grad):
        return grad.to("cpu").to(ctx.source), None


class Mover:
    """Moves values to a card. Masks and positions go to every layer of card B, so the last few are remembered."""

    def __init__(self, keep: int = 8):
        self.recent = deque(maxlen=keep)  # (source, device, copy); holding the source keeps the match certain

    def __call__(self, value, device):
        device = torch.device(device)
        if isinstance(value, torch.Tensor):
            if value.device == device:
                return value
            if value.requires_grad:
                return Across.apply(value, device)
            for source, where, copy in self.recent:
                if source is value and where == device:
                    return copy
            copy = value.to("cpu").to(device)
            self.recent.append((value, device, copy))
            return copy
        if isinstance(value, (tuple, list)):
            return type(value)(self(v, device) for v in value)
        if isinstance(value, dict):
            return {k: self(v, device) for k, v in value.items()}
        return value


def device_map(skeleton, layers, cut: int) -> dict[str, str]:
    """Where each part of the model is loaded: layers from `cut` on card B, everything else on card A."""
    place = {}

    def walk(module, name):
        if module is layers:
            place.update({f"{name}.{i}": CARDS[i >= cut] for i in range(len(layers))})
        elif any(m is layers for m in module.modules()):
            for child, m in module.named_children():
                walk(m, f"{name}.{child}" if name else child)
        else:
            place[name] = CARDS[0]

    walk(skeleton, "")
    return place


def connect(layers, devices) -> None:
    """Hooks that move each layer's inputs to that layer's card, and the last layer's output back to card A."""
    move = Mover()
    for layer, device in zip(layers, devices):
        layer.register_forward_pre_hook(
            lambda _m, args, kwargs, device=device: (move(args, device), move(kwargs, device)), with_kwargs=True)
    layers[-1].register_forward_hook(lambda _m, _args, out: move(out, devices[0]))


def load(path, first_share: float, **kwargs):
    """Load a causal language model over both cards. Returns it with the hand-offs installed."""
    from accelerate.hooks import remove_hook_from_submodules
    from transformers import AutoConfig, AutoModelForCausalLM
    from mosv.core import text_core

    refuse_wsl()
    if torch.cuda.device_count() < 2:
        raise SystemExit("--cards 2 needs both cards visible")
    for card, share in enumerate((SHARE_A, SHARE_B)):
        torch.cuda.set_per_process_memory_fraction(share, card)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path))
    layers = text_core(skeleton).layers
    cut = cut_at(len(layers), first_share)
    model = AutoModelForCausalLM.from_pretrained(path, device_map=device_map(skeleton, layers, cut), **kwargs)
    remove_hook_from_submodules(model)  # accelerate's own hand-offs copy straight from card to card
    connect(text_core(model).layers, [CARDS[i >= cut] for i in range(len(layers))])
    return model


def place_steer(steer, layers) -> None:
    """Put each steer layer's router and experts on the card that layer is on."""
    for l in steer.layers:
        device = next(layers[l].parameters()).device
        steer.gate[l] = steer.gate[l].to("cpu").to(device)
        steer.experts[l] = {k: v.detach().to("cpu").to(device).requires_grad_() for k, v in steer.experts[l].items()}
        if steer.routed[l].device.type == "cuda":
            steer.routed[l] = steer.routed[l].to("cpu").to(device)


def clip(parameters, limit: float) -> None:
    """Gradient clipping whose total is added up on the CPU (the ready-made one copies between the cards)."""
    grads = [p.grad for p in parameters if p.grad is not None]
    total = sum(float(g.detach().float().pow(2).sum()) for g in grads) ** 0.5
    if total > limit:
        for g in grads:
            g.mul_(limit / (total + 1e-6))
