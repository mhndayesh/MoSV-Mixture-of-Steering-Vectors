"""Qwen3 GGUF: write the base model plus the router and experts as ONE file that stock llama.cpp runs (arch hy_v3).

model.build_gguf calls build(). With all experts at zero the output equals plain Qwen3 exactly (checked 2026-11-25:
5 of 5 greedy answers identical to the qwen3 GGUF, same speed).

Why hy_v3: it is the one llama.cpp architecture with Qwen3's attention (per-head q/k RMSNorm before RoPE, NEOX
RoPE, GQA) that lets each layer be dense OR MoE (a layer is MoE when it has ffn_gate_inp) and adds an always-on
shared expert. So every layer stays the original Qwen3 layer; at the steer layers the original MLP becomes the
shared expert and the topic experts sit next to it. Gating: sigmoid, top-1, weights normalised, so the picked
expert's output is added with weight exactly 1.
"""

import sys
from pathlib import Path

import gguf
import numpy as np


def copy_metadata(reader, writer, moe: dict) -> None:
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name.replace("qwen3.", "hy_v3.", 1), field.contents(), kind, sub_type=sub)
    writer.add_expert_count(len(moe["classes"]))
    writer.add_expert_used_count(1)
    writer.add_expert_feed_forward_length(moe["ff"])
    writer.add_expert_shared_feed_forward_length(int(reader.fields["qwen3.feed_forward_length"].contents()))
    writer.add_expert_weights_norm(True)
    writer.add_expert_weights_scale(1.0)
    writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    writer.add_array("steer.classes", moe["classes"])  # Extra key, ignored by llama.cpp; names expert k.


def tensor_list(reader, moe: dict) -> list:
    """Every Qwen3 tensor (steer-layer MLPs renamed to the shared expert) plus the new gate and expert tensors."""
    out = []
    for t in reader.tensors:
        name = t.name
        for layer in moe["layers"]:
            for part in ("gate", "up", "down"):
                if name == f"blk.{layer}.ffn_{part}.weight":
                    name = f"blk.{layer}.ffn_{part}_shexp.weight"
        out.append((name, t))
    for layer, parts in moe["layers"].items():
        out += [(f"blk.{layer}.ffn_{key}.weight", array) for key, array in parts.items()]
    return out


def source_reader(path: Path):
    reader = gguf.GGUFReader(path)
    if reader.fields["general.architecture"].contents() != "qwen3":
        sys.exit("source must be a qwen3 GGUF")
    return reader


def build(source: Path, out: Path, moe: dict) -> None:
    """Write the full GGUF: the base copied from `source` (a qwen3 GGUF) plus the router and experts in `moe`.

    moe is experts_qwen3.Steer.to_moe(): {"classes", "ff", "layers": {layer: {"gate_inp", "gate_exps", "up_exps", "down_exps"}}}.
    """
    write(source_reader(source), out, moe)


def write(reader, out: Path, moe: dict) -> None:
    """Write the hy_v3 GGUF: every source tensor (steer-layer MLPs renamed to the shared expert) + gates/experts."""
    writer = gguf.GGUFWriter(str(out), "hy_v3")
    copy_metadata(reader, writer, moe)
    tensors = tensor_list(reader, moe)
    for name, t in tensors:
        if isinstance(t, np.ndarray):
            writer.add_tensor_info(name, t.shape, t.dtype, t.nbytes)
        else:
            writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, t in tensors:
        writer.write_tensor_data(t if isinstance(t, np.ndarray) else t.data)
    writer.close()
    print(f"wrote {out} with experts {moe['classes']} at layers {sorted(moe['layers'])}")
