"""Export Qwen4-35B-A3B MoSV Story GGUF via Shared-Expert Expansion (`ffn_*_shexp: 512 -> 768`, `Q8_0`).

Why `shexp` expansion instead of `expert_count = 257/258`:
  * Verified empirically on llama.cpp 2.86.1 (`qwen4exp`): changing `expert_count` from 256 to 257 or 258
    corrupts output even with all-zero extra experts and all-zero extra router rows.
  * Keeping `expert_count = 256` 100% untouched and expanding `expert_shared_feed_forward_length: 512 -> 768`
    fits our exact `ff = 256` trained MoSV expert in 8-bit `Q8_0` precision (`+67 MB` total) with zero
    disruption to any of Qwen4's 256 routed experts!
"""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch

from mosv.gguf_qwen4 import DEFAULT_GGML_DIR, GGMLQuantizer, _align_up, _read_gguf_layout

SHEXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_shexp\.weight$")


def build_qwen4_shexp_gguf(
    src_shard1: Path,
    out_dir: Path,
    steer_ckpt: Path,
    out_prefix: str = "MoSV-Qwen4-35B-A3B-Story-Env8-UD-Q4_K_M",
    shexp_gate_comp: float = 1.0,
    ggml_dir: Path = DEFAULT_GGML_DIR,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    quant = GGMLQuantizer(ggml_dir)

    ck = torch.load(steer_ckpt, map_location="cpu", weights_only=False)
    st = ck.get("steer", ck)
    steer_layers = set(int(l) for l in st["layers"])
    ff = int(st["ff"])
    assert ff == 256, f"Expected ff=256, got {ff}"

    ver, align, kvs, tensors, data_start = _read_gguf_layout(src_shard1)

    new_kvs = []
    for k, vt, v_raw in kvs:
        if k == "qwen4exp.expert_shared_feed_forward_length":
            old_ff = struct.unpack("<I", v_raw)[0]
            assert old_ff == 512, f"Expected shared_ff=512, got {old_ff}"
            v_raw = struct.pack("<I", old_ff + ff)
        elif k == "general.name":
            nb = out_prefix.encode("utf-8")
            v_raw = struct.pack("<Q", len(nb)) + nb
        new_kvs.append((k, vt, v_raw))

    # Precompute modified tensor payloads (only tiny ~1.5 MB each!)
    mod_payloads: dict[int, bytes] = {}
    new_tensors = []
    cur_off = 0
    sq_comp = math.sqrt(float(shexp_gate_comp))

    with src_shard1.open("rb") as fin:
        for idx, t in enumerate(tensors):
            name, dims, tt = t["name"], list(t["dims"]), t["type"]
            orig_nbytes = quant.row_size(tt, dims[0]) * (int(np.prod(dims[1:])) if len(dims) > 1 else 1)

            m = SHEXP_RE.match(name)
            if m:
                li, kind = int(m.group(1)), m.group(2)
                fin.seek(data_start + t["offset"])
                orig_bytes = fin.read(orig_nbytes)

                if kind in ("gate", "up"):
                    # dims = [2048, 512] -> [2048, 768]: append 256 rows cleanly!
                    assert dims == [2048, 512], f"Unexpected {name} {dims}"
                    extra_rows_bytes = quant.row_size(tt, 2048) * ff
                    if li in steer_layers:
                        w = st["experts"][li][kind][0].float().numpy()
                        if kind == "up":
                            w = w * sq_comp
                        extra = quant.quantize_2d(w, tt)
                    else:
                        extra = bytes(extra_rows_bytes)
                    payload = orig_bytes + extra
                    dims = [2048, 512 + ff]
                else:
                    # down: dims = [512, 2048] -> [768, 2048]: append 256 cols to EVERY row (2048 rows)!
                    assert dims == [512, 2048], f"Unexpected {name} {dims}"
                    orig_row_b = quant.row_size(tt, 512)
                    extra_row_b = quant.row_size(tt, ff)
                    new_row_b = quant.row_size(tt, 512 + ff)
                    assert new_row_b == orig_row_b + extra_row_b, f"Non-additive row_size for type={tt}: {new_row_b} != {orig_row_b}+{extra_row_b}"
                    if li in steer_layers:
                        d = st["experts"][li]["down"][0].float().numpy() * sq_comp  # [2048, 256]
                        extra_all = quant.quantize_2d(d, tt)
                    else:
                        extra_all = bytes(extra_row_b * 2048)
                    # Interleave row-by-row: orig_row (512 elems) + extra_row (256 elems) for all 2048 rows
                    chunks = bytearray(new_row_b * 2048)
                    for r in range(2048):
                        dst0 = r * new_row_b
                        chunks[dst0 : dst0 + orig_row_b] = orig_bytes[r * orig_row_b : (r + 1) * orig_row_b]
                        chunks[dst0 + orig_row_b : dst0 + new_row_b] = extra_all[r * extra_row_b : (r + 1) * extra_row_b]
                    payload = bytes(chunks)
                    dims = [512 + ff, 2048]

                mod_payloads[idx] = payload
                new_nbytes = len(payload)
            else:
                new_nbytes = orig_nbytes

            new_tensors.append({
                "name": name, "dims": dims, "type": tt, "new_offset": cur_off,
                "orig_offset": t["offset"], "orig_nbytes": orig_nbytes, "new_nbytes": new_nbytes,
            })
            cur_off = _align_up(cur_off + new_nbytes, align)

    out_shard1 = out_dir / f"{out_prefix}-00001-of-00002.gguf"
    out_shard2 = out_dir / f"{out_prefix}-00002-of-00002.gguf"
    src_shard2 = src_shard1.with_name(src_shard1.name.replace("00001-of-00002", "00002-of-00002"))

    print(f"[gguf4-shexp] Writing {out_shard1} (expert_count=256 untouched, shared_ff=512->768)...", flush=True)
    with src_shard1.open("rb") as fin, out_shard1.open("wb") as fout:
        fout.write(b"GGUF")
        fout.write(struct.pack("<IQQ", ver, len(new_tensors), len(new_kvs)))
        for k, vt, v_raw in new_kvs:
            kb = k.encode("utf-8")
            fout.write(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + v_raw)
        for nt in new_tensors:
            nb = nt["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(nt["dims"])) + struct.pack("<" + "Q" * len(nt["dims"]), *nt["dims"]) + struct.pack("<IQ", nt["type"], nt["new_offset"]))

        new_ds = _align_up(fout.tell(), align)
        fout.write(b"\x00" * (new_ds - fout.tell()))

        buf = 64 * 1024 * 1024
        for idx, nt in enumerate(new_tensors):
            tp = new_ds + nt["new_offset"]
            if fout.tell() < tp:
                fout.write(b"\x00" * (tp - fout.tell()))
            if idx in mod_payloads:
                fout.write(mod_payloads[idx])
            else:
                fin.seek(data_start + nt["orig_offset"])
                rem = nt["orig_nbytes"]
                while rem > 0:
                    c = fin.read(min(buf, rem))
                    fout.write(c)
                    rem -= len(c)

    if src_shard2.exists():
        if out_shard2.exists():
            out_shard2.unlink()
        try:
            os.link(src_shard2, out_shard2)
        except OSError:
            shutil.copy2(src_shard2, out_shard2)

    print(f"[gguf4-shexp] DONE in {time.time() - t0:.1f}s -> {out_shard1} ({out_shard1.stat().st_size / 2**30:.2f} GiB)", flush=True)
    return out_shard1


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Qwen4-35B-A3B MoSV GGUF via shared-expert expansion (512 -> 768)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steer-ckpt", required=True)
    ap.add_argument("--name", default="MoSV-Qwen4-35B-A3B-Story-Env8-UD-Q4_K_M")
    ap.add_argument("--shexp-gate-comp", type=float, default=1.0)
    args = ap.parse_args()
    build_qwen4_shexp_gguf(Path(args.src), Path(args.out_dir), Path(args.steer_ckpt), args.name, args.shexp_gate_comp)


if __name__ == "__main__":
    main()
