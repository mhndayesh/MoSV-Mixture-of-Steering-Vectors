"""Qwen3 GGUF: write the base model plus the router and experts as ONE file in llama.cpp's hy_v3 architecture.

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
    top_k = max(1, min(len(moe["classes"]), int(moe.get("top_k", 1))))
    writer.add_expert_count(len(moe["classes"]))
    writer.add_expert_used_count(top_k)
    writer.add_expert_feed_forward_length(moe["ff"])
    writer.add_expert_shared_feed_forward_length(int(reader.fields["qwen3.feed_forward_length"].contents()))
    writer.add_expert_weights_norm(True)
    writer.add_expert_weights_scale(1.0)
    gating = gguf.ExpertGatingFuncType.SOFTMAX if top_k > 1 else gguf.ExpertGatingFuncType.SIGMOID
    writer.add_expert_gating_func(gating)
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


def scale_moe_layers(moe: dict, layer_scales: dict[int, float]) -> dict:
    """Return a copy of `moe` with each layer's `down_exps` multiplied by `layer_scales.get(layer, 1.0)`."""
    scaled_layers = {}
    for layer, parts in moe["layers"].items():
        s = float(layer_scales.get(int(layer), 1.0))
        new_parts = dict(parts)
        if s != 1.0:
            new_parts["down_exps"] = (parts["down_exps"].astype(np.float32) * s).astype(parts["down_exps"].dtype)
        scaled_layers[layer] = new_parts
    return {**moe, "layers": scaled_layers}


def build(source: Path, out: Path, moe: dict) -> None:
    """Write the full GGUF: the base copied from `source` (a qwen3 GGUF) plus the router and experts in `moe`.

    moe is experts_qwen3.Steer.to_moe(): {"classes", "ff", "layers": {layer: {"gate_inp", "gate_exps", "up_exps", "down_exps"}}}.
    """
    write(source_reader(source), out, moe)


def patch_inplace(out: Path, moe: dict) -> bool:
    """Fast in-place update of MoSV gate/expert tensors inside an existing hy_v3 GGUF (~0.04s vs ~7.1s full copy).

    Returns True if patched cleanly in-place, or False if `out` is missing or its layout differs (caller should `build`).
    """
    if not out.exists():
        return False
    try:
        reader = gguf.GGUFReader(out)
        if reader.fields["general.architecture"].contents() != "hy_v3":
            return False
        top_k = max(1, min(len(moe["classes"]), int(moe.get("top_k", 1))))
        if int(reader.fields["hy_v3.expert_count"].contents()) != len(moe["classes"]):
            return False
        if int(reader.fields["hy_v3.expert_used_count"].contents()) != top_k:
            return False
        if int(reader.fields["hy_v3.expert_feed_forward_length"].contents()) != int(moe["ff"]):
            return False
        by_name = {t.name: t for t in reader.tensors}
        writes: list[tuple[int, bytes]] = []
        for layer, parts in moe["layers"].items():
            for key, array in parts.items():
                tname = f"blk.{layer}.ffn_{key}.weight"
                t = by_name.get(tname)
                arr = np.ascontiguousarray(array)
                if t is None or int(t.data.nbytes) != int(arr.nbytes):
                    return False
                writes.append((int(t.data_offset), arr.tobytes()))
        del reader
        with out.open("r+b") as f:
            for offset, payload in writes:
                f.seek(offset)
                f.write(payload)
        return True
    except Exception:  # noqa: BLE001
        return False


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
