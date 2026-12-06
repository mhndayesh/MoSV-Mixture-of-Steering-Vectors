"""Qwen3 experts in PyTorch, laid out exactly like the hy_v3 GGUF (mosv/gguf_qwen3.py), so training = shipping.

At each steer layer the original MLP stays (the GGUF's shared expert) and a gated expert is added:
    out = mlp(x) + expert_k(x),  k = argmax(gate @ x)   (llama.cpp: sigmoid, top-1, weight normalised to 1)
Expert 0 is "none" (adds nothing). x is the layer's normed MLP input, the same tensor llama.cpp feeds its gate.

Unlike Gemma 4 (which RMS-normalises each expert's output before multiplying by w2), hy_v3 adds expert_k(x) raw, so
unconstrained training lets ||gate|| * ||up|| * ||down|| grow cubically over thousands of steps and overpower the
shared MLP. `clamp_norms_` projects each expert's matrices onto scale-invariant Frobenius balls after each optimizer
step, keeping training and the exported GGUF identical while guaranteeing bounded steering strength at any dataset size.
"""

from __future__ import annotations

import math

import numpy as np
import torch

LAYERS = (9, 18, 27)
FF = 128  # Expert width: sampling and learning measured the same speed at 64-512 (2026-11-26).
GATE_SCALE = 0.025  # per-expert Frobenius cap = GATE_SCALE * sqrt(ff * width) (init is 0.02 * sqrt(ff * width))
DOWN_SCALE = 0.16   # per-expert Frobenius cap = DOWN_SCALE * sqrt(width) (~8.1 on Qwen3-4B; released all7d used ~5.8)


def cap_norm_(t: torch.Tensor, limit: float) -> None:
    """In-place per-expert max-norm projection: keeps `||t[k]||_F <= limit` without changing slices already inside."""
    norms = t.detach().float().flatten(1).norm(dim=1).clamp_min(limit).view(-1, 1, 1)
    t.mul_((limit / norms).to(t.dtype))


class Steer:
    def __init__(self, classes: list[str], width: int, device: str, ff: int = FF, seed: int = 0,
                 layers: tuple[int, ...] = LAYERS, gate_cap: float | None = None, down_cap: float | None = None):
        g = torch.Generator().manual_seed(seed)
        n = len(classes) - 1  # trainable experts; expert 0 = none
        self.classes, self.ff, self.width, self.layers = list(classes), ff, width, tuple(layers)
        self.gate_cap = float(GATE_SCALE * math.sqrt(ff * width) if gate_cap is None else gate_cap)
        self.down_cap = float(DOWN_SCALE * math.sqrt(width) if down_cap is None else down_cap)
        self.gate = {l: torch.zeros(len(classes), width, device=device) for l in self.layers}
        small = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(device).requires_grad_()  # noqa: E731
        # down starts at zero, so a fresh Steer leaves the model exactly unchanged.
        self.experts = {l: {"gate": small(n, ff, width), "up": small(n, ff, width),
                            "down": torch.zeros(n, width, ff, device=device, requires_grad=True)} for l in self.layers}
        # Keep routing counters on the card so forward passes do not stall waiting on 3 GPU-to-CPU syncs per batch.
        self.routed = {l: torch.zeros(len(classes), dtype=torch.long, device=device) for l in self.layers}
        self.hooks = []

    def parameters(self) -> list[torch.Tensor]:
        return [t for parts in self.experts.values() for t in parts.values()]

    @torch.no_grad()
    def clamp_norms_(self) -> None:
        """Project every expert slice onto `(gate_cap, gate_cap, down_cap)` so cubic SwiGLU gain cannot run away."""
        for e in self.experts.values():
            cap_norm_(e["gate"], self.gate_cap)
            cap_norm_(e["up"], self.gate_cap)
            cap_norm_(e["down"], self.down_cap)

    def attach(self, model) -> None:
        for layer in self.layers:
            self.hooks.append(model.model.layers[layer].mlp.register_forward_hook(self._hook(layer)))

    def _hook(self, layer: int):
        def add_expert(_module, inputs, output):
            x = inputs[0]
            pick = (x.float() @ self.gate[layer].T).argmax(-1)
            self.routed[layer] += torch.bincount(pick.flatten(), minlength=len(self.classes))
            extra = torch.zeros_like(output)
            e = self.experts[layer]
            for k in range(1, len(self.classes)):
                mask = pick == k
                if not bool(mask.any()):
                    continue
                h = x[mask]
                # the learner's own number format (fp16 or bf16)
                part = lambda name: e[name][k - 1].T.to(h.dtype)  # noqa: E731
                hidden = torch.nn.functional.silu(h @ part("gate")) * (h @ part("up"))
                extra = extra.index_put((mask,), hidden @ part("down"))
            return output + extra
        return add_expert

    def routed_share(self) -> dict:
        """Share of tokens each layer sent to each expert since the last call; then resets the counters."""
        out = {}
        for layer, counts in self.routed.items():
            counts_cpu = counts.cpu()
            total = max(int(counts_cpu.sum()), 1)
            out[layer] = {c: round(int(n) / total, 4) for c, n in zip(self.classes, counts_cpu)}
            counts.zero_()
        return out

    def to_moe(self) -> dict:
        """The dict gguf_qwen3.build writes into the GGUF (expert 0 = zeros)."""
        layers = {}
        for layer in self.layers:
            e = {k: v.detach().float().cpu() for k, v in self.experts[layer].items()}
            zero = lambda t: torch.cat([torch.zeros_like(t[:1]), t]).half().numpy()  # noqa: E731
            layers[layer] = {"gate_inp": self.gate[layer].float().cpu().numpy().astype(np.float32),
                             "gate_exps": zero(e["gate"]), "up_exps": zero(e["up"]), "down_exps": zero(e["down"])}
        return {"classes": self.classes, "ff": self.ff, "layers": layers}

    def state(self) -> dict:
        return {"classes": self.classes, "ff": self.ff, "layers": list(self.layers),
                "gate": {l: g.cpu() for l, g in self.gate.items()},
                "experts": {l: {k: v.detach().cpu() for k, v in e.items()} for l, e in self.experts.items()}}

    def load(self, state: dict) -> None:
        with torch.no_grad():
            for layer in self.layers:
                self.gate[layer].copy_(state["gate"][layer])
                for key, value in state.get("experts", {}).get(layer, {}).items():
                    self.experts[layer][key].copy_(value)
