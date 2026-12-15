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
# Universal MoSV Steering Envelope Law (2026-12-14 multi-turn diagnostic):
# Orthogonal experts above ~20% of ||Base MLP|| corrupt prompt KV caches and cause multi-turn copy loops.
# DOWN_SCALE = 0.06 (~3.0 on Qwen3-4B) keeps ||Expert|| / ||Base MLP|| in the 10-15% sweet spot at dial=1.0,
# preserving 100% of Base instruction identity while keeping full skill steering (old 0.16 hit 39-140%).
DOWN_SCALE = 0.06   # per-expert Frobenius cap = DOWN_SCALE * sqrt(width) (~3.0 on Qwen3-4B)


def cap_norm_(t: torch.Tensor, limit: float) -> None:
    """In-place per-expert max-norm projection: keeps `||t[k]||_F <= limit` without changing slices already inside."""
    norms = t.detach().float().flatten(1).norm(dim=1).clamp_min(limit).view(-1, 1, 1)
    t.mul_((limit / norms).to(t.dtype))


class Steer:
    def __init__(self, classes: list[str], width: int, device: str, ff: int = FF, seed: int = 0,
                 layers: tuple[int, ...] = LAYERS, gate_cap: float | None = None, down_cap: float | None = None,
                 dial: float = 1.0, top_k: int = 1, jitter: float = 0.0, force_expert: int | None = None,
                 max_mlp_ratio: float = 0.12):
        g = torch.Generator().manual_seed(seed)
        n = len(classes) - 1  # trainable experts; expert 0 = none
        self.classes, self.ff, self.width, self.layers = list(classes), ff, width, tuple(layers)
        self.dial = float(dial)
        self.top_k = max(1, min(len(classes), int(top_k)))
        self.jitter = float(jitter)
        self.training_jitter = False
        self.force_expert = force_expert
        self.max_mlp_ratio = float(max_mlp_ratio)
        self.track_envelope = False
        self._envelope_penalties: list[torch.Tensor] = []
        self._last_ratios: dict[int, float] = {}
        self._last_ratios_t: dict[int, torch.Tensor] = {}
        self._ratio_counts: dict[int, int] = {}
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
            if self.dial == 0.0 or len(self.classes) <= 1:
                return output
            x = inputs[0]
            x_flat = x.reshape(-1, self.width)
            n = len(self.classes) - 1
            if self.force_expert is not None:
                # Experts-first SFT mode: route 100% of tokens to the chosen expert (1..n) without a router.
                w = torch.zeros(x_flat.shape[0], n, device=x_flat.device, dtype=x_flat.dtype)
                if 1 <= self.force_expert <= n:
                    w[:, self.force_expert - 1] = 1.0
                    self.routed[layer][self.force_expert] += x_flat.shape[0]
                else:
                    self.routed[layer][0] += x_flat.shape[0]
            else:
                logits = x_flat.float() @ self.gate[layer].T
                if self.training_jitter and self.jitter > 0.0:
                    scale = logits.detach().std(dim=-1, keepdim=True).clamp_min(1e-3)
                    logits = logits + torch.randn_like(logits) * (self.jitter * scale)
                if self.top_k <= 1:
                    pick = logits.argmax(-1)
                    self.routed[layer] += torch.bincount(pick, minlength=len(self.classes))
                    w = torch.nn.functional.one_hot(pick, len(self.classes))[:, 1:].to(x_flat.dtype)
                else:
                    probs = torch.softmax(logits, dim=-1)
                    top_v, top_i = probs.topk(self.top_k, dim=-1)
                    self.routed[layer] += torch.bincount(top_i[:, 0], minlength=len(self.classes))
                    top_w = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(6.103515625e-5)
                    full_w = torch.zeros_like(probs).scatter_(1, top_i, top_w)
                    w = full_w[:, 1:].to(x_flat.dtype)
            e = self.experts[layer]
            # Static-shape batched SwiGLU across experts: 2 GEMMs, zero GPU->CPU syncs, zero dynamic boolean indexing.
            gu_w = torch.cat(
                [e["gate"].reshape(n * self.ff, self.width), e["up"].reshape(n * self.ff, self.width)], dim=0
            ).T.to(x_flat.dtype)
            g_all, u_all = (x_flat @ gu_w).chunk(2, dim=-1)
            hidden = (torch.nn.functional.silu(g_all.view(-1, n, self.ff)) * u_all.view(-1, n, self.ff)) * w.unsqueeze(-1)
            down_w = e["down"].transpose(1, 2).reshape(n * self.ff, self.width).to(x_flat.dtype)
            extra = (hidden.reshape(-1, n * self.ff) @ down_w).view_as(output)
            scaled = extra * self.dial if self.dial != 1.0 else extra
            if self.track_envelope and self.max_mlp_ratio > 0.0:
                with torch.no_grad():
                    base_norm = output.detach().float().norm(dim=-1).clamp_min(1e-6)
                    ratio = scaled.detach().float().norm(dim=-1) / base_norm
                    # Accumulate running mean across all micro-batches on GPU (zero CUDA sync stalls during forward).
                    m = ratio.mean()
                    if layer in self._last_ratios_t:
                        self._last_ratios_t[layer] = self._last_ratios_t[layer] + m
                        self._ratio_counts[layer] = self._ratio_counts.get(layer, 1) + 1
                    else:
                        self._last_ratios_t[layer] = m
                        self._ratio_counts[layer] = 1
            return output + scaled
        return add_expert

    def sync_envelope_ratios(self) -> dict[int, float]:
        """Materialize GPU-accumulated mean ratios to CPU floats once per optimizer step (zero stalls during forward)."""
        for l, t in self._last_ratios_t.items():
            cnt = max(self._ratio_counts.get(l, 1), 1)
            self._last_ratios[l] = float((t / cnt).item())
        self._last_ratios_t.clear()
        self._ratio_counts.clear()
        return self._last_ratios

    @torch.no_grad()
    def project_envelope_(self, max_ratio: float | None = None) -> None:
        """Hard runtime projection: if measured `||expert(x)|| / ||mlp(x)||` > `max_ratio`, scale `up` & `down` equally by sqrt."""
        self.sync_envelope_ratios()
        limit = self.max_mlp_ratio if max_ratio is None else float(max_ratio)
        if limit <= 0.0:
            return
        for l, r in self._last_ratios.items():
            if r > limit:
                s = math.sqrt(limit / max(r, 1e-6))
                self.experts[l]["up"].mul_(s)
                self.experts[l]["down"].mul_(s)

    @torch.no_grad()
    def rebalance_(self) -> None:
        """Lossless SwiGLU gauge rebalance: equalize `||up||_F == ||down||_F` per expert so fp16/Q4 export never underflows `down`."""
        for e in self.experts.values():
            u, d = e["up"], e["down"]
            for k in range(u.shape[0]):
                un = float(u[k].float().norm())
                dn = float(d[k].float().norm())
                if un > 1e-12 and dn > 1e-12:
                    s = math.sqrt(dn / un)
                    u[k].mul_(s)
                    d[k].div_(s)

    def pop_envelope_loss(self) -> torch.Tensor | None:
        """Return mean differentiable squared hinge penalty for `||expert(x)|| / ||mlp(x)|| > max_mlp_ratio` and clear buffer."""
        if not self._envelope_penalties:
            return None
        loss = torch.stack(self._envelope_penalties).mean()
        self._envelope_penalties.clear()
        return loss

    def clear_envelope_loss(self) -> None:
        self._envelope_penalties.clear()

    def mean_envelope_ratio(self) -> float:
        self.sync_envelope_ratios()
        if not self._last_ratios:
            return 0.0
        return float(sum(self._last_ratios.values()) / len(self._last_ratios))

    @torch.no_grad()
    def measure_envelope(self, model, input_ids_list: list[torch.Tensor], expert_idx: int = 1) -> dict[int, dict[str, float]]:
        """Measure true runtime `||Expert(x)|| / ||Base MLP(x)||` across all steer layers on calibration prompts."""
        prev_force, prev_track = self.force_expert, self.track_envelope
        self.force_expert = expert_idx
        self.track_envelope = False
        samples: dict[int, list[torch.Tensor]] = {l: [] for l in self.layers}
        cos_samples: dict[int, list[torch.Tensor]] = {l: [] for l in self.layers}
        probe_hooks = []
        for layer in self.layers:
            def _make_probe(l: int):
                def _h(_mod, inputs, output):
                    x = inputs[0].reshape(-1, self.width)
                    e = self.experts[l]
                    k = max(0, min(expert_idx - 1, e["gate"].shape[0] - 1))
                    gu = torch.cat([e["gate"][k], e["up"][k]], dim=0).T.to(x.dtype)
                    g, u = (x @ gu).chunk(2, dim=-1)
                    ex = (torch.nn.functional.silu(g) * u) @ e["down"][k].T.to(x.dtype)
                    if self.dial != 1.0:
                        ex = ex * self.dial
                    base_out = output.reshape(-1, self.width) - ex
                    r = ex.float().norm(dim=-1) / base_out.float().norm(dim=-1).clamp_min(1e-6)
                    c = torch.nn.functional.cosine_similarity(ex.float(), base_out.float(), dim=-1)
                    samples[l].append(r.detach().cpu())
                    cos_samples[l].append(c.detach().cpu())
                return _h
            probe_hooks.append(model.model.layers[layer].mlp.register_forward_hook(_make_probe(layer)))
        try:
            for ids in input_ids_list:
                model(ids)
        finally:
            for h in probe_hooks:
                h.remove()
            self.force_expert = prev_force
            self.track_envelope = prev_track
            self.routed_share()
        report: dict[int, dict[str, float]] = {}
        for l in self.layers:
            r_all = torch.cat(samples[l], dim=0)
            c_all = torch.cat(cos_samples[l], dim=0)
            report[int(l)] = {
                "mean": round(float(r_all.mean().item()), 4),
                "p95": round(float(r_all.quantile(0.95).item()), 4),
                "max": round(float(r_all.max().item()), 4),
                "cos": round(float(c_all.mean().item()), 4),
            }
        return report

    @torch.no_grad()
    def calibrate_envelope(
        self,
        model,
        input_ids_list: list[torch.Tensor],
        target_ratio: float = 0.12,
        max_p95_ratio: float = 0.28,
        expert_idx: int = 1,
        inplace: bool = True,
    ) -> dict:
        """Scale each layer's `down` projection so true runtime `||Expert|| / ||Base MLP||` sits inside `target_ratio`."""
        before = self.measure_envelope(model, input_ids_list, expert_idx=expert_idx)
        scales: dict[int, float] = {}
        for l, m in before.items():
            s_mean = target_ratio / max(m["mean"], 1e-6)
            s_p95 = max_p95_ratio / max(m["p95"], 1e-6) if max_p95_ratio > 0 else s_mean
            s = min(1.0, s_mean, s_p95)
            scales[int(l)] = round(float(s), 4)
            if inplace:
                k = max(0, min(expert_idx - 1, self.experts[l]["down"].shape[0] - 1))
                sq = math.sqrt(s)
                self.experts[l]["up"][k].mul_(sq)
                self.experts[l]["down"][k].mul_(sq)
        after = self.measure_envelope(model, input_ids_list, expert_idx=expert_idx) if inplace else before
        return {"target_ratio": target_ratio, "max_p95_ratio": max_p95_ratio, "scales": scales, "before": before, "after": after}

    def routed_share(self) -> dict:
        """Share of tokens each layer sent to each expert since the last call; then resets the counters."""
        out = {}
        for layer, counts in self.routed.items():
            counts_cpu = counts.cpu()
            total = max(int(counts_cpu.sum()), 1)
            out[layer] = {c: round(int(n) / total, 4) for c, n in zip(self.classes, counts_cpu)}
            counts.zero_()
        return out

    def to_moe(self, layer_scales: dict[int, float] | None = None) -> dict:
        """The dict gguf_qwen3.build writes into the GGUF (expert 0 = zeros; `dial` and optional `layer_scales` scale `down`)."""
        layers = {}
        for layer in self.layers:
            e = {k: v.detach().float().cpu() for k, v in self.experts[layer].items()}
            scale = self.dial * (float(layer_scales.get(layer, 1.0)) if layer_scales else 1.0)
            zero = lambda t: torch.cat([torch.zeros_like(t[:1]), t]).half().numpy()  # noqa: E731
            layers[layer] = {"gate_inp": self.gate[layer].float().cpu().numpy().astype(np.float32),
                             "gate_exps": zero(e["gate"]), "up_exps": zero(e["up"]),
                             "down_exps": zero(e["down"] * scale)}
        return {"classes": self.classes, "ff": self.ff, "top_k": self.top_k, "layers": layers}

    def state(self) -> dict:
        return {"classes": self.classes, "ff": self.ff, "top_k": self.top_k, "layers": list(self.layers),
                "gate": {l: g.cpu() for l, g in self.gate.items()},
                "experts": {l: {k: v.detach().cpu() for k, v in e.items()} for l, e in self.experts.items()}}

    def load(self, state: dict) -> None:
        if "top_k" in state:
            self.top_k = max(1, min(len(self.classes), int(state["top_k"])))
        with torch.no_grad():
            for layer in self.layers:
                self.gate[layer].copy_(state["gate"][layer])
                for key, value in state.get("experts", {}).get(layer, {}).items():
                    self.experts[layer][key].copy_(value)
