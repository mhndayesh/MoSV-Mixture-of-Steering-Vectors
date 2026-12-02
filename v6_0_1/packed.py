"""Run a Gemma 4 GGUF inside PyTorch with its weights still packed (Q4_0, Q4_K, Q6_K, Q8_0), so the experts train on the
exact weights that ship.

The base never changes, so its weights only have to be unpacked while a layer computes: the file stays its own size on the
card (12B at Q4_0: about 7 GB) and gradients pass through to the experts as usual. Only the text model is loaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

BF16 = torch.bfloat16
HEAD_ROWS = 32768  # words of the output layer unpacked at a time
# PyTorch module -> GGUF tensor, inside one layer
LAYER_LINEAR = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
                "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
LAYER_NORM = {"input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm", "pre_feedforward_layernorm": "ffn_norm",
              "post_feedforward_layernorm": "post_ffw_norm", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm"}


def f16(raw: torch.Tensor) -> torch.Tensor:
    """Pairs of bytes (last dimension 2) -> float32."""
    return raw.contiguous().view(torch.float16).float()


def unpack_q4_0(b: torch.Tensor) -> torch.Tensor:
    """(rows, blocks, 18 bytes) -> (rows, blocks * 32) in bf16."""
    q = b[..., 2:]
    values = torch.cat([q & 15, q >> 4], -1).to(torch.int8) - 8
    return (values * f16(b[..., :2]).to(BF16)).flatten(1)


def unpack_q8_0(b: torch.Tensor) -> torch.Tensor:
    return (b[..., 2:].contiguous().view(torch.int8) * f16(b[..., :2]).to(BF16)).flatten(1)


def unpack_q4_k(b: torch.Tensor) -> torch.Tensor:
    """(rows, blocks, 144 bytes): 8 groups of 32 values, each with a 6-bit scale and a 6-bit minimum."""
    d, dmin, s, q = f16(b[..., :2]), f16(b[..., 2:4]), b[..., 4:16], b[..., 16:]
    a, m, c = s[..., 0:4], s[..., 4:8], s[..., 8:12]
    scale = torch.cat([a & 63, (c & 15) | ((a >> 2) & 48)], -1)
    low = torch.cat([m & 63, (c >> 4) | ((m >> 2) & 48)], -1)
    q = q.unflatten(-1, (4, 32))
    values = torch.stack([q & 15, q >> 4], -2).flatten(-3, -2)
    return (values * (d * scale).to(BF16).unsqueeze(-1) - (dmin * low).to(BF16).unsqueeze(-1)).flatten(1)


def unpack_q6_k(b: torch.Tensor) -> torch.Tensor:
    """(rows, blocks, 210 bytes): 16 groups of 16 values; 4 low bits and 2 high bits are stored apart."""
    low, high, scale, d = b[..., :128], b[..., 128:192], b[..., 192:208], f16(b[..., 208:210])
    low = low.unflatten(-1, (2, 64))
    low = torch.stack([low & 15, low >> 4], -2).flatten(-3)
    high = high.unflatten(-1, (2, 32))
    high = torch.stack([(high >> k) & 3 for k in (0, 2, 4, 6)], -2).flatten(-3)
    values = (low | (high << 4)).to(torch.int8) - 32
    scale = (d * scale.contiguous().view(torch.int8)).to(BF16)
    return (values.unflatten(-1, (16, 16)) * scale.unsqueeze(-1)).flatten(1)


FORMATS = {"Q4_0": (18, unpack_q4_0), "Q8_0": (34, unpack_q8_0), "Q4_K": (144, unpack_q4_k), "Q6_K": (210, unpack_q6_k)}


class Packed(nn.Module):
    """A weight matrix kept packed. rows(a, b) unpacks a part of it, to bf16."""

    def __init__(self, tensor, device: str):
        super().__init__()
        kind = tensor.tensor_type.name
        columns, rows = int(tensor.shape[0]), int(tensor.shape[1])
        if kind in FORMATS:
            size, self.unpack = FORMATS[kind]
            raw = torch.from_numpy(np.array(tensor.data)).view(torch.uint8).reshape(rows, -1, size)
        elif kind in ("F16", "F32"):
            self.unpack = lambda w: w.to(BF16)
            raw = torch.from_numpy(np.array(tensor.data)).reshape(rows, columns).to(BF16)
        elif kind == "BF16":
            self.unpack = lambda w: w
            raw = torch.from_numpy(np.array(tensor.data)).contiguous().view(BF16).reshape(rows, columns)
        else:
            raise SystemExit(f"{tensor.name}: GGUF type {kind} is not supported (use Q4_0, Q4_K_M, Q8_0 or F16)")
        self.kind, self.shape = kind, (rows, columns)
        self.register_buffer("raw", raw.to(device), persistent=False)

    def rows(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        return self.unpack(self.raw[start:end])


class PackedLinear(nn.Module):
    def __init__(self, tensor, device: str):
        super().__init__()
        self.packed = Packed(tensor, device)

    def forward(self, x):
        return nn.functional.linear(x, self.packed.rows())


class HeadSlice(torch.autograd.Function):
    """hidden @ (some rows of the output matrix). The rows are unpacked again for the backward pass instead of being kept:
    kept, the whole output layer (262k words) would need 2 GB."""

    @staticmethod
    def forward(ctx, hidden, packed, start, end):
        ctx.packed, ctx.span = packed, (start, end)
        return hidden @ packed.rows(start, end).T

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.packed.rows(*ctx.span), None, None, None


class PackedHead(nn.Module):
    def __init__(self, packed: Packed):
        super().__init__()
        self.packed = packed

    def forward(self, hidden):
        hidden = hidden.to(BF16)
        return torch.cat([HeadSlice.apply(hidden, self.packed, s, min(s + HEAD_ROWS, self.packed.shape[0]))
                          for s in range(0, self.packed.shape[0], HEAD_ROWS)], -1)


class PackedEmbedding(nn.Module):
    def __init__(self, packed: Packed, scale: float):
        super().__init__()
        self.packed, self.scale = packed, scale

    def forward(self, ids):
        unique, where = ids.unique(return_inverse=True)
        return self.packed.unpack(self.packed.raw[unique])[where] * torch.tensor(self.scale, dtype=BF16, device=ids.device)


def put(root: nn.Module, name: str, new: nn.Module) -> None:
    *path, last = name.split(".")
    for part in path:
        root = getattr(root, part)
    setattr(root, last, new)


def load_gemma4(gguf_file: Path, hf: Path, device: str = "cuda:0"):
    """The Gemma 4 text model with packed weights. `hf` gives the configuration and the tokenizer, not the weights."""
    from v6_0_1.core import use_gguf_py
    use_gguf_py()
    import gguf
    from transformers import AutoConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    config = AutoConfig.from_pretrained(hf)
    config = getattr(config, "text_config", config)
    tensors = {t.name: t for t in gguf.GGUFReader(gguf_file).tensors}
    with torch.device("meta"):
        model = Gemma4UnifiedForCausalLM(config)
    core, used = model.model, {"rope_freqs.weight"}

    def take(name: str):
        used.add(name)
        return tensors[name]

    vector = lambda name: torch.from_numpy(np.array(take(name).data)).to(device, BF16)  # noqa: E731
    words = Packed(take("token_embd.weight"), device)
    core.embed_tokens, model.lm_head = PackedEmbedding(words, config.hidden_size ** 0.5), PackedHead(words)
    core.rotary_emb = type(core.rotary_emb)(config).to(device)
    core.norm.weight = nn.Parameter(vector("output_norm.weight"), requires_grad=False)
    for i, layer in enumerate(core.layers):
        for module, name in LAYER_LINEAR.items():
            # a layer without its own value matrix shares the key matrix (attention_k_eq_v)
            full = f"blk.{i}.{name}.weight"
            if full in tensors:
                put(layer, module, PackedLinear(take(full), device))
        for module, name in LAYER_NORM.items():
            if f"blk.{i}.{name}.weight" in tensors:
                layer.get_submodule(module).weight = nn.Parameter(vector(f"blk.{i}.{name}.weight"), requires_grad=False)
        layer.layer_scalar = vector(f"blk.{i}.layer_output_scale.weight")
    if left := sorted(set(tensors) - used):
        raise SystemExit(f"{gguf_file}: tensors not used: {left[:5]} ({len(left)})")
    if empty := [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]:
        raise SystemExit(f"{gguf_file}: not filled: {empty[:5]} ({len(empty)})")
    return model
