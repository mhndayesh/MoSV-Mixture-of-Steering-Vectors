"""Which base model the code works on, and everything that differs between base models.

The method is the same for every model. What differs is kept here, in one place: file locations, the steer layers,
the end-of-turn token, how the experts sit in the model and in the GGUF, and how many answers a card writes at once.

    gemma    Gemma 4 12B: the learner is the full model loaded in 4-bit (NF4), answers come from the Q4_K_M GGUF.
             The default. Its folders are named by its tag: data_review/v6_0_1/ and checkpoints/v6_0_1/.
    gemma12b Gemma 4 12B, Google's QAT Q4_0 GGUF, trained on that file itself (packed.py).
    qwen4b   Qwen3-4B Instruct, experts on layers 9 / 18 / 27.
    others   described in full under [models.<name>] in mosv.toml (own()).

Set MOSV_MODEL before any command, e.g. PowerShell: $env:MOSV_MODEL = "qwen4b"; python -m mosv.train --run NAME
The choice is read once, when this module is first imported: one process works on one model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from mosv.config import CONFIG, ROOT

ENV = "MOSV_MODEL"


@dataclass(frozen=True)
class Target:
    name: str
    tag: str                 # the name of the model's folders under data_review/ and checkpoints/
    hf: Path                 # Hugging Face weights folder (the learner, and the recommended sampling)
    base_gguf: Path          # the plain model llama.cpp writes answers with
    gguf_dir: Path           # where built models go (outside the repo)
    data: Path               # private working files of this model
    runs: Path               # training runs
    layers: tuple[int, ...]  # the layers that carry experts
    stop: str                # end-of-turn token: the last target of every answer
    slots: tuple[int, int]   # parallel answers per card, in the order of the [writer] cards in mosv.toml
    four_bit: bool           # load the learner in 4-bit (needed when the bf16 model does not fit one card)
    server_flags: tuple = ()  # extra llama-server flags for the writer
    family: str = "gemma4"   # "gemma4" or "qwen3": how the experts sit in the model and in the GGUF
    packed: bool = False     # train on the base GGUF itself, weights kept packed (packed.py); hf gives only config and tokenizer


def built_in(name: str, tag: str, family: str, folder: str, gguf: str, layers: tuple, stop: str, slots: tuple, four_bit: bool,
             server_flags: tuple = (), packed: bool = False) -> Target:
    """A model the code knows. Its files come from [models.<name>] in mosv.toml, or models/<folder>/ in the repo."""
    section = CONFIG.get("models", {}).get(name, {})
    place = lambda key, default: ROOT / Path(section.get(key, default))  # noqa: E731
    slots = section.get("slots", CONFIG.get("writer", {}).get("slots", slots))
    flags = section.get("server_flags", server_flags)
    return Target(name, tag, place("hf", f"models/{folder}/hf"), place("base_gguf", f"models/{folder}/{gguf}"),
                  place("gguf_dir", f"models/{folder}/mosv"), ROOT / "data_review" / tag, ROOT / "checkpoints" / tag,
                  layers, stop, tuple(slots), four_bit, tuple(flags), family, packed)


def own(name: str, s: dict) -> Target:
    """A model described in full under [models.<name>] in mosv.toml."""
    missing = [k for k in ("family", "hf", "base_gguf", "gguf_dir", "layers", "stop") if k not in s]
    if missing or s["family"] not in FAMILIES:
        raise SystemExit(f"mosv.toml [models.{name}]: needs {missing or 'family = one of ' + str(FAMILIES)}")
    return Target(name, name, ROOT / s["hf"], ROOT / s["base_gguf"], ROOT / s["gguf_dir"], ROOT / "data_review" / name,
                  ROOT / "checkpoints" / name, tuple(s["layers"]), s["stop"],
                  tuple(s.get("slots", CONFIG.get("writer", {}).get("slots", (8, 8)))), bool(s.get("four_bit", False)),
                  tuple(s.get("server_flags", ())), s["family"], bool(s.get("packed", False)))


FAMILIES = ("qwen3", "gemma4")
TARGETS = {
    "gemma": built_in("gemma", "v6_0_1", "gemma4", "gemma4-12b", "gemma-4-12b-it-Q4_K_M.gguf", (12, 24, 36), "<turn|>", (13, 16), True),
    # Google's own 4-bit Gemma (QAT, Q4_0), trained and shipped on the very same weights.
    "gemma12b": built_in("gemma12b", "gemma12b", "gemma4", "gemma4-12b-qat", "gemma-4-12b-it-qat-q4_0.gguf", (12, 24, 36), "<turn|>", (6, 8),
                         False, ("--no-mmap",), True),
    # Speed (2026-11-30, two 16 GB cards): 24 + 32 slots of 3,072 tokens with a q8_0 KV cache next to the 4.3 GB Q8_0 file.
    # -bs = sampling on the GPU: CPU sampling halved both cards when they wrote at once (500 -> 786 tok/s).
    "qwen4b": built_in("qwen4b", "qwen4b", "qwen3", "qwen3-4b", "Qwen3-4B-Instruct-2507-Q8_0.gguf", (9, 18, 27), "<|im_end|>",
                       (24, 32), False, ("-bs",)),
}
TARGETS |= {name: own(name, s) for name, s in CONFIG.get("models", {}).items() if name not in TARGETS}


def pick(name: str | None) -> Target:
    if (name or "gemma") not in TARGETS:
        raise SystemExit(f"{ENV}={name!r}: unknown model, choose one of {sorted(TARGETS)}")
    return TARGETS[name or "gemma"]


TARGET = pick(os.environ.get(ENV))


def need(*places: Path) -> None:
    """Stop with a clear message when a file or folder of the model is missing."""
    if missing := [str(p) for p in places if not p.exists()]:
        raise SystemExit(f"model {TARGET.name!r}: not found: {', '.join(missing)}. Set [models.{TARGET.name}] in mosv.toml (docs/QUICKSTART.md)")


def make_steer(classes: list[str], width: int, device: str, ff: int | None = None, seed: int = 0):
    """The experts for this model, laid out exactly as its GGUF runs them (training = shipping)."""
    size = {} if ff is None else {"ff": ff}
    if TARGET.family == "gemma4":
        from mosv.experts_gemma4 import GemmaSteer

        return GemmaSteer(classes, width, TARGET.layers, device, seed=seed, **size)
    from mosv.experts_qwen3 import Steer  # Qwen3 layout (llama.cpp arch hy_v3): out = mlp(x) + expert_k(x)

    return Steer(classes, width, device, seed=seed, layers=TARGET.layers, **size)


def router_hooks(core, steer, grabbed: dict) -> list:
    """Hooks that put each steer layer's router input, for the batch being read (texts x positions x width), into grabbed[layer].

    The router must see exactly what llama.cpp feeds its gate matrix. Gemma: the hidden state entering the
    feed-forward block, RMS-normalised and divided by sqrt(width). Qwen3 (hy_v3): the normed MLP input, as it is.
    """
    def keep(layer, change):
        return lambda _module, args: grabbed.__setitem__(layer, change(args[0].float()))

    if TARGET.family == "gemma4":
        from mosv.experts_gemma4 import rms

        return [core.layers[l].pre_feedforward_layernorm.register_forward_pre_hook(
            keep(l, lambda h: rms(h) * steer.width ** -0.5)) for l in steer.layers]
    return [core.layers[l].mlp.register_forward_pre_hook(keep(l, lambda x: x)) for l in steer.layers]


def build_gguf(steer, out: Path, patch_inplace: bool = False) -> None:
    """Write the shippable model: the base GGUF plus the router and experts of `steer`. CPU only; needs gguf-py."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.family == "gemma4":
        from mosv import gguf_gemma4

        gguf_gemma4.build(TARGET.base_gguf, out, steer.gguf_layers(), steer.classes, steer.ff)
    else:
        from mosv import gguf_qwen3

        moe = steer.to_moe()
        if not (patch_inplace and gguf_qwen3.patch_inplace(out, moe)):
            gguf_qwen3.build(TARGET.base_gguf, out, moe)


def strength(steer) -> dict:
    """How hard each layer's experts push, per dimension, for the log. Gemma: the output scale w2 (starts at 0).
    Qwen3: the experts' last matrix, "down" (starts at 0). Both leave the model unchanged at 0."""
    key = "w2" if "w2" in next(iter(steer.experts.values())) else "down"
    return {f"{key}_per_dim": {l: round(float(e[key].detach().norm()) / steer.width ** 0.5, 4) for l, e in steer.experts.items()}}
