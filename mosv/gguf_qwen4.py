"""Export a native 257-expert (`expert_count: 256 -> 257`) Qwen4-35B-A3B (`qwen4exp`) GGUF for llama.cpp / LM Studio.

Takes:
  * Source Unsloth Qwen4-35B-A3B split GGUF (`00001-of-00002.gguf` + `00002-of-00002.gguf`)
  * Rebalanced MoSV expert checkpoint (`steer_qwen4_routed_env8.pt`, ff=256 -> zero-padded bit-identically to ff=512)
  * Trained native 257th-row router (`router_qwen4_257.pt`, w_256 for all 40 layers + exact mean_p256 rescale)

Streams Shard 1 in 64 MB chunks (~25s on NVMe), quantizes ONLY the 6 steer layers' [2048, 512] slices using
LM Studio's own `ggml-base.dll::ggml_quantize_chunk` (exact Q4_K / Q5_K / Q6_K bytes), appends all-zero slices on
non-steer layers, and hard-links Shard 2 (PLE table, untouched, 0 extra disk space).
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch

DEFAULT_GGML_DIR = Path(r"C:\Users\mhnda\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.86.1")
ALIGN = 32
EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
GATE_INP_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")


class GGMLQuantizer:
    """Thin ctypes wrapper around `ggml-base.dll` (`ggml_quantize_chunk`, `ggml_row_size`)."""

    def __init__(self, dll_dir: Path = DEFAULT_GGML_DIR):
        os.add_dll_directory(str(dll_dir))
        self.lib = ctypes.CDLL(str(dll_dir / "ggml-base.dll"))
        self.lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.lib.ggml_row_size.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t

    def row_size(self, ggml_type: int, ne0: int) -> int:
        return int(self.lib.ggml_row_size(int(ggml_type), int(ne0)))

    def quantize_2d(self, mat_f32: np.ndarray, ggml_type: int) -> bytes:
        """Quantize contiguous float32 [nrows, ne0] matrix to exact ggml block bytes."""
        arr = np.ascontiguousarray(mat_f32, dtype=np.float32)
        nrows, ne0 = arr.shape
        out_bytes = self.row_size(ggml_type, ne0) * nrows
        buf = ctypes.create_string_buffer(out_bytes)
        written = int(
            self.lib.ggml_quantize_chunk(
                int(ggml_type),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.cast(buf, ctypes.c_void_p),
                0,
                int(nrows),
                int(ne0),
                None,
            )
        )
        if written != out_bytes:
            raise RuntimeError(f"ggml_quantize_chunk wrote {written} bytes, expected {out_bytes} (type={ggml_type})")
        return buf.raw


def _align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) // align * align


def _read_gguf_layout(path: Path):
    """Parse GGUF v3 header, raw KV entries (with exact types), tensor descriptors, and data_start offset."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rbytes_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)

        def read_val_raw(vt: int) -> bytes:
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vt in sizes:
                return f.read(sizes[vt])
            if vt == 8:
                raw_n = f.read(8)
                n = struct.unpack("<Q", raw_n)[0]
                return raw_n + f.read(n)
            if vt == 9:
                hdr = f.read(12)
                at, al = struct.unpack("<IQ", hdr)
                chunks = [hdr]
                if at in sizes:
                    chunks.append(f.read(sizes[at] * al))
                else:
                    for _ in range(al):
                        chunks.append(read_val_raw(at))
                return b"".join(chunks)
            raise ValueError(f"Unknown GGUF value type {vt}")

        kvs = []
        align = ALIGN
        for _ in range(n_kv):
            k_raw = rbytes_str()
            k = k_raw.decode("utf-8")
            vt = struct.unpack("<I", f.read(4))[0]
            v_raw = read_val_raw(vt)
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", v_raw)[0]
            kvs.append((k, vt, v_raw))

        tensors = []
        for _ in range(n_tensors):
            name = rbytes_str().decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": tt, "offset": off})

        data_start = _align_up(f.tell(), align)
        file_size = path.stat().st_size

    # Compute exact original byte size of each tensor from sorted offsets
    by_off = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for pos, idx in enumerate(by_off):
        cur_off = tensors[idx]["offset"]
        nxt_off = tensors[by_off[pos + 1]]["offset"] if pos + 1 < len(by_off) else (file_size - data_start)
        tensors[idx]["slot_bytes"] = nxt_off - cur_off
    return ver, align, kvs, tensors, data_start


def build_qwen4_257_gguf(
    src_shard1: Path,
    out_dir: Path,
    steer_ckpt: Path,
    router_ckpt: Path,
    out_prefix: str = "MoSV-Qwen4-35B-A3B-Story-Env8-UD-Q4_K_M",
    ggml_dir: Path = DEFAULT_GGML_DIR,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    quant = GGMLQuantizer(ggml_dir)

    ck = torch.load(steer_ckpt, map_location="cpu", weights_only=False)
    st = ck.get("steer", ck)
    rk = torch.load(router_ckpt, map_location="cpu", weights_only=False)
    w_256_map: dict[int, torch.Tensor] = rk["w_256"]
    steer_metrics: dict[int, dict] = rk["steer_metrics"]
    steer_layers = set(int(l) for l in st["layers"])

    ver, align, kvs, tensors, data_start = _read_gguf_layout(src_shard1)

    # Update metadata: expert_count 256 -> 257 and general.name
    new_kvs = []
    for k, vt, v_raw in kvs:
        if k == "qwen4exp.expert_count":
            old_ec = struct.unpack("<I", v_raw)[0]
            if old_ec != 256:
                raise ValueError(f"Expected expert_count=256, found {old_ec}")
            v_raw = struct.pack("<I", 257)
        elif k == "general.name":
            nb = out_prefix.encode("utf-8")
            v_raw = struct.pack("<Q", len(nb)) + nb
        new_kvs.append((k, vt, v_raw))

    # Prepare appended bytes for every modified tensor & compute new offsets
    appends: dict[int, bytes] = {}
    new_tensors = []
    cur_off = 0
    for idx, t in enumerate(tensors):
        name = t["name"]
        dims = list(t["dims"])
        tt = t["type"]
        orig_nbytes = quant.row_size(tt, dims[0]) * int(np.prod(dims[1:])) if len(dims) > 1 else quant.row_size(tt, dims[0])

        extra = b""
        m_gate = GATE_INP_RE.match(name)
        m_exps = EXPS_RE.match(name)
        if m_gate:
            li = int(m_gate.group(1))
            assert dims == [2048, 256] and tt == 0, f"Unexpected {name} {dims} type={tt}"
            w_row = w_256_map[li].float().numpy() if li in w_256_map else np.full((2048,), -10.0, dtype=np.float32)
            extra = np.ascontiguousarray(w_row, dtype=np.float32).tobytes()
            dims = [2048, 257]
        elif m_exps:
            li, kind = int(m_exps.group(1)), m_exps.group(2)
            assert dims[2] == 256, f"Unexpected {name} {dims}"
            slice_bytes = quant.row_size(tt, dims[0]) * dims[1]
            assert orig_nbytes == slice_bytes * 256, f"Size mismatch on {name}: {orig_nbytes} vs {slice_bytes*256}"
            if li in steer_layers:
                ex = st["experts"][li]
                # Rescale up & down equally by sqrt(1 / mean_p256) so p_256 * Expert(x) == exact 8.0% flat envelope!
                rescale = float(steer_metrics[li]["down_rescale_for_env8"])
                sq = math.sqrt(rescale)
                if kind == "gate":
                    mat = np.zeros((512, 2048), dtype=np.float32)
                    g = ex["gate"][0].float().numpy()  # [ff, 2048]
                    mat[: g.shape[0], :] = g
                elif kind == "up":
                    mat = np.zeros((512, 2048), dtype=np.float32)
                    u = ex["up"][0].float().numpy() * sq
                    mat[: u.shape[0], :] = u
                elif kind == "down":
                    mat = np.zeros((2048, 512), dtype=np.float32)
                    d = ex["down"][0].float().numpy() * sq  # [2048, ff]
                    mat[:, : d.shape[1]] = d
                else:
                    raise ValueError(kind)
                extra = quant.quantize_2d(mat, tt)
            else:
                # Non-steer layer: all-zero quantized block bytes (zero expert, never routed)
                extra = bytes(slice_bytes)
            dims = [dims[0], dims[1], 257]

        appends[idx] = extra
        new_nbytes = orig_nbytes + len(extra)
        new_tensors.append({
            "name": name, "dims": dims, "type": tt, "new_offset": cur_off,
            "orig_offset": t["offset"], "orig_nbytes": orig_nbytes, "new_nbytes": new_nbytes,
        })
        cur_off = _align_up(cur_off + new_nbytes, align)

    out_shard1 = out_dir / f"{out_prefix}-00001-of-00002.gguf"
    out_shard2 = out_dir / f"{out_prefix}-00002-of-00002.gguf"
    src_shard2 = src_shard1.with_name(src_shard1.name.replace("00001-of-00002", "00002-of-00002"))

    # Write Shard 1 streaming in 64 MB chunks
    print(f"[gguf4] Writing {out_shard1} (streaming 23.7 GB)...", flush=True)
    with src_shard1.open("rb") as fin, out_shard1.open("wb") as fout:
        fout.write(b"GGUF")
        fout.write(struct.pack("<IQQ", ver, len(new_tensors), len(new_kvs)))
        for k, vt, v_raw in new_kvs:
            kb = k.encode("utf-8")
            fout.write(struct.pack("<Q", len(kb)))
            fout.write(kb)
            fout.write(struct.pack("<I", vt))
            fout.write(v_raw)
        for nt in new_tensors:
            nb = nt["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)))
            fout.write(nb)
            fout.write(struct.pack("<I", len(nt["dims"])))
            fout.write(struct.pack("<" + "Q" * len(nt["dims"]), *nt["dims"]))
            fout.write(struct.pack("<IQ", nt["type"], nt["new_offset"]))

        new_data_start = _align_up(fout.tell(), align)
        fout.write(b"\x00" * (new_data_start - fout.tell()))

        buf_sz = 64 * 1024 * 1024
        for idx, nt in enumerate(new_tensors):
            target_pos = new_data_start + nt["new_offset"]
            if fout.tell() < target_pos:
                fout.write(b"\x00" * (target_pos - fout.tell()))
            fin.seek(data_start + nt["orig_offset"])
            rem = nt["orig_nbytes"]
            while rem > 0:
                chunk = fin.read(min(buf_sz, rem))
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {nt['name']}")
                fout.write(chunk)
                rem -= len(chunk)
            if appends[idx]:
                fout.write(appends[idx])

    # Hard-link Shard 2 (PLE n-gram table, untouched, 0 extra disk space!)
    if src_shard2.exists():
        if out_shard2.exists():
            out_shard2.unlink()
        try:
            os.link(src_shard2, out_shard2)
            print(f"[gguf4] Hard-linked untouched Shard 2 -> {out_shard2}", flush=True)
        except OSError:
            shutil.copy2(src_shard2, out_shard2)
            print(f"[gguf4] Copied Shard 2 -> {out_shard2}", flush=True)

    print(f"[gguf4] DONE in {time.time() - t0:.1f}s -> {out_shard1} ({out_shard1.stat().st_size / 2**30:.2f} GiB)", flush=True)
    return out_shard1


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 257-expert Qwen4-35B-A3B MoSV GGUF")
    ap.add_argument("--src", required=True, help="Source Qwen4-35B-A3B-*-00001-of-00002.gguf")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steer-ckpt", required=True)
    ap.add_argument("--router-ckpt", required=True)
    ap.add_argument("--name", default="MoSV-Qwen4-35B-A3B-Story-Env8-UD-Q4_K_M")
    args = ap.parse_args()
    build_qwen4_257_gguf(Path(args.src), Path(args.out_dir), Path(args.steer_ckpt), Path(args.router_ckpt), args.name)


if __name__ == "__main__":
    main()
