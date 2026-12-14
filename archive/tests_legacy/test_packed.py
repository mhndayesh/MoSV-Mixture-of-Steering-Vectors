"""The packed-weight unpackers must give the same numbers as llama.cpp's own gguf package (to bf16 rounding). CPU only.

Run (repo root):  python -m pytest tests/test_packed.py -q
"""

import numpy as np
import pytest
import torch

from mosv.core import use_gguf_py

use_gguf_py()  # [tools] gguf_py of your mosv.toml, carried over by tests/conftest.py
gguf = pytest.importorskip("gguf", reason="needs llama.cpp's gguf package: pip install gguf, or set [tools] gguf_py "
                                          "in mosv.toml to the gguf-py folder of a llama.cpp checkout")
from mosv import packed  # noqa: E402


def fake(kind: str, rows: int = 6, columns: int = 512):
    """A GGUF tensor with random bytes, whose scales are kept finite."""
    size, _ = packed.FORMATS[kind]
    block, _ = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[kind]]
    raw = np.random.default_rng(0).integers(0, 256, (rows, columns // block, size), dtype=np.uint8)
    scale = np.random.default_rng(1).uniform(0.01, 0.2, (rows, columns // block, 2)).astype(np.float16)
    places = {"Q4_0": [0], "Q8_0": [0], "Q4_K": [0, 2], "Q6_K": [208]}[kind]
    for n, at in enumerate(places):
        raw[..., at:at + 2] = scale[..., n:n + 1].copy().view(np.uint8)
    data = raw.reshape(rows, -1)
    tensor = type("T", (), {"name": "w", "tensor_type": gguf.GGMLQuantizationType[kind], "shape": (columns, rows), "data": data})()
    return tensor, gguf.quants.dequantize(data, gguf.GGMLQuantizationType[kind])


@pytest.mark.parametrize("kind", sorted(packed.FORMATS))
def test_unpacking_matches_llama_cpp(kind):
    tensor, want = fake(kind)
    got = packed.Packed(tensor, "cpu")
    assert got.rows().shape == (6, 512)
    assert torch.allclose(got.rows().float(), torch.from_numpy(want), rtol=0.02, atol=0.1 if kind == "Q4_K" else 1e-3)
    assert torch.equal(got.rows(2, 4), got.rows()[2:4])


def test_the_head_gives_the_same_scores_and_gradient_as_a_plain_matrix(monkeypatch):
    monkeypatch.setattr(packed, "HEAD_ROWS", 4)  # 6 rows: two slices
    p = packed.Packed(fake("Q4_0")[0], "cpu")
    a, b = (torch.ones(3, 512, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    out, plain = packed.PackedHead(p)(a), b @ p.rows().T
    assert torch.equal(out, plain)
    out.float().square().sum().backward(); plain.float().square().sum().backward()  # noqa: E702
    assert torch.allclose(a.grad.float(), b.grad.float(), rtol=0.02, atol=1.0)


def test_the_embedding_picks_the_right_rows():
    p = packed.Packed(fake("Q4_0")[0], "cpu")
    ids = torch.tensor([[5, 0, 5], [2, 2, 1]])
    assert torch.equal(packed.PackedEmbedding(p, 1.0)(ids), p.rows()[ids])
