"""Which base model the v6.0.1 stages work on, and everything that differs between base models.

The method (gate, tell-check-keep, supervised training, evaluation) is the same for every model. What differs is
kept here, in one place: file locations, the steer layers, the end-of-turn token, how the experts sit in the model
and in the GGUF, and how many answers a card writes at once.

    gemma    Gemma 4 12B: the shipped v6.0.1 run. The default, so every old command behaves as before.
    qwen4b   Qwen3-4B Instruct, experts on layers 9 / 18 / 27. Chosen by setting MOSV_MODEL=qwen4b before any stage,
             e.g. PowerShell: $env:MOSV_MODEL = "qwen4b"; python -m v6_0_1.train --run NAME

The choice is read once, when this module is first imported: one process works on one model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = "MOSV_MODEL"


@dataclass(frozen=True)
class Target:
    name: str
    tag: str                 # prefix of the report files in results/
    hf: Path                 # Hugging Face weights folder (the learner, and the recommended sampling)
    base_gguf: Path          # the plain model llama.cpp writes answers with
    gguf_dir: Path           # where built models go (outside the repo)
    data: Path               # private working files of this version
    runs: Path               # training runs
    layers: tuple[int, ...]  # the layers that carry experts
    stop: str                # end-of-turn token: the last target of every answer
    slots: tuple[int, int]   # parallel answers on Vulkan0 (it also drives the display) and on Vulkan1
    four_bit: bool           # load the learner in 4-bit (needed when the bf16 model does not fit one 16 GB card)
    server_flags: tuple = ()  # extra llama-server flags for the writer


TARGETS = {
    "gemma": Target("gemma", "v6_0_1", Path("C:/llm/models/gemma4-12b/hf"),
                    Path("C:/llm/models/gemma4-12b/gemma-4-12b-it-Q4_K_M.gguf"), Path("C:/llm/models/gemma4-12b/v6_0_1"),
                    ROOT / "data_review" / "v6_0_1", ROOT / "checkpoints" / "v6_0_1", (12, 24, 36), "<turn|>", (13, 16), True),
    # Speed (2026-11-30): a Q8_0 writer (4.3 GB, not the 8 GB F16) leaves room for more parallel answers. 3,072
    # tokens of q8_0 KV cost about 0.23 GB per slot (36 layers x 2,048 values per token); the display card already
    # holds 3.4 GB: 24 slots = about 13 GB on it, 32 = about 12 GB on the other. The learner is bf16: in v6.0.1 it
    # trains alone, after the writing is done, so it has the whole card.
    "qwen4b": Target("qwen4b", "qwen4b", Path("C:/llm/models/qwen3-4b-steer/hf"),
                     Path("C:/llm/models/qwen3-4b-steer/Qwen3-4B-Instruct-2507-Q8_0.gguf"), Path("C:/llm/models/qwen3-4b-steer/qwen4b"),
                     ROOT / "data_review" / "qwen4b", ROOT / "checkpoints" / "qwen4b", (9, 18, 27), "<|im_end|>", (24, 32), False,
                     # -bs = sampling on the GPU. With both cards writing at once, CPU sampling copied every slot's
                     # 152k-word scores to the host each step and halved both cards: 500 -> 786 tok/s measured
                     # 2026-11-30 (alone: 507 and 618). Checked: temperature varies, greedy repeats, a seed repeats.
                     ("-bs",)),
}


def pick(name: str | None) -> Target:
    if (name or "gemma") not in TARGETS:
        raise SystemExit(f"{ENV}={name!r}: unknown model, choose one of {sorted(TARGETS)}")
    return TARGETS[name or "gemma"]


TARGET = pick(os.environ.get(ENV))


def make_steer(classes: list[str], width: int, device: str, ff: int | None = None, seed: int = 0):
    """The experts for this model, laid out exactly as its GGUF runs them (training = shipping)."""
    size = {} if ff is None else {"ff": ff}
    if TARGET.name == "gemma":
        from v6.steer import GemmaSteer

        return GemmaSteer(classes, width, TARGET.layers, device, seed=seed, **size)
    from v5.steer import LAYERS, Steer  # Qwen3 layout (llama.cpp arch hy_v3): out = mlp(x) + expert_k(x)

    assert LAYERS == TARGET.layers, "v5.steer.LAYERS and the qwen4b target must name the same layers"
    return Steer(classes, width, device, seed=seed, **size)


def router_hooks(core, steer, grabbed: dict) -> list:
    """Hooks that put each steer layer's router input, for the batch being read (texts x positions x width), into grabbed[layer].

    The router must see exactly what llama.cpp feeds its gate matrix. Gemma: the hidden state entering the
    feed-forward block, RMS-normalised and divided by sqrt(width). Qwen3 (hy_v3): the normed MLP input, as it is.
    """
    def keep(layer, change):
        return lambda _module, args: grabbed.__setitem__(layer, change(args[0].float()))

    if TARGET.name == "gemma":
        from v6.steer import rms

        return [core.layers[l].pre_feedforward_layernorm.register_forward_pre_hook(
            keep(l, lambda h: rms(h) * steer.width ** -0.5)) for l in steer.layers]
    return [core.layers[l].mlp.register_forward_pre_hook(keep(l, lambda x: x)) for l in steer.layers]


def build_gguf(steer, out: Path) -> None:
    """Write the shippable model: the base GGUF plus the router and experts of `steer`. CPU only; needs gguf-py."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.name == "gemma":
        from moe import gemma_host

        gemma_host.build(TARGET.base_gguf, out, steer.gguf_layers(), steer.classes, steer.ff)
    else:
        from moe import live_gguf

        live_gguf.build(TARGET.base_gguf, out, steer.to_moe())


def strength(steer) -> dict:
    """How hard each layer's experts push, per dimension, for the log. Gemma: the output scale w2 (starts at 0).
    Qwen3: the experts' last matrix, "down" (starts at 0). Both leave the model unchanged at 0."""
    key = "w2" if "w2" in next(iter(steer.experts.values())) else "down"
    return {f"{key}_per_dim": {l: round(float(e[key].detach().norm()) / steer.width ** 0.5, 4) for l, e in steer.experts.items()}}
