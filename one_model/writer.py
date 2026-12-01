"""Write answers with the SAME model object that is being trained: no second copy, no llama.cpp, no GGUF between.

The trainer loads Qwen3-4B once (Hugging Face, frozen) and hooks the experts (v5.steer.Steer) onto it. This file runs
that model's own layers with a key/value cache, many answers at once. It keeps no weights: it reads the model's and the
experts' live tensors, so an answer written after an optimizer step already uses the new experts.

Why not model.generate(): it has no refilling of finished slots, and it runs the experts' training hook, which asks the
GPU a yes/no question per expert per layer per token (each one waits for the card).

Speed: a step is about 1,500 small operations, and launching them from Python takes longer than the card needs to do
them. So on a GPU each kind of step is recorded once (torch.cuda.graph, 0.1 s) and then replayed as one launch.
Measured 2026-12-01, one RX 9070 XT, 32 answers: 800 tok/s launched one by one, 1,040 replayed, same tokens.

Memory: one token of cache is 147 KB for Qwen3-4B. Lanes keep it small: answers start in a lane with many short rows;
one that outgrows it is parked and finished later in a lane with fewer, longer rows (its text is read again, 0.1 s).

Sampling follows llama.cpp's order (top-k, then top-p, then temperature), because the shipped model runs there and
every earlier number was measured there. Each answer draws from its own seed, so the slot it lands in does not matter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

CHECK_EVERY = 8  # steps between looks at which answers have ended (each look waits for the card)
ROUND = 256      # the cache is read up to the longest answer, rounded up to this (one recorded step per size)
LANES = ((24, 1536), (12, 3072))  # (rows, tokens per row: prompt + answer), used in this order: 5.4 GB each
PREFILL_TOKENS = 8192  # prompt tokens read in one go


@dataclass
class Job:
    prompt: list[int]
    max_new: int
    seed: int = 0
    out: list[int] = field(default_factory=list)  # the answer's tokens, the stop token not included
    finish: str = ""                              # "stop", "length", or "loop" (see Writer.run's is_loop)


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def pick_token(logits, u, temperature: float, top_k: int, top_p: float):
    """One token per row. u: one uniform random number per row. temperature 0 = greedy."""
    if temperature == 0:
        return logits.argmax(-1)
    top, ids = logits.float().topk(top_k, dim=-1)        # sorted, best first
    p = top.softmax(-1)
    cut = p.cumsum(-1) - p >= top_p                       # a token goes when the better ones already reach top_p
    p = (top / temperature).masked_fill(cut, -torch.inf).softmax(-1)
    rank = (p.cumsum(-1) < u[:, None]).sum(-1).clamp(max=top_k - 1)
    rank = torch.minimum(rank, (~cut).sum(-1) - 1)        # rounding must not reach a cut token
    return ids.gather(1, rank[:, None]).squeeze(1)


def use_fast_cores() -> None:
    """Keep this process on the i7-14700F's performance cores: on the efficiency cores a step took 55 ms, not 29."""
    import ctypes
    import os
    if os.name == "nt" and os.cpu_count() == 28:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 0xFFFF)


class Writer:
    def __init__(self, model, steer=None, lanes=LANES, stop: tuple[int, ...] = (), graphs: bool = True):
        cfg, w = model.config, model.model.embed_tokens.weight
        self.model, self.steer, self.lanes, self.stop = model, steer, tuple(lanes), stop
        self.device, self.dtype, self.graphs = w.device, w.dtype, graphs and w.device.type == "cuda"
        self.heads, self.kv_heads, self.dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.layers = list(model.model.layers)
        self.longest = max(length for _, length in self.lanes)
        freq = model.model.rotary_emb.inv_freq.float().to(self.device)
        angle = torch.outer(torch.arange(self.longest, device=self.device).float(), freq)
        angle = torch.cat((angle, angle), dim=-1)
        self.cos, self.sin = angle.cos().to(self.dtype), angle.sin().to(self.dtype)

    def _open(self, slots: int, max_len: int) -> None:
        self.slots, self.max_len = slots, max_len
        shape = (slots, self.kv_heads, max_len, self.dim)
        self.cache = [(torch.zeros(shape, device=self.device, dtype=self.dtype),
                       torch.zeros(shape, device=self.device, dtype=self.dtype)) for _ in self.layers]
        self.tokens = torch.zeros(slots, dtype=torch.long, device=self.device)  # the last token of each row
        self.pos = torch.zeros(slots, dtype=torch.long, device=self.device)     # the cache column it goes to
        self.luck = torch.zeros((slots, self.longest), device=self.device)      # each answer's own random numbers
        self.recorded = {}

    def _close(self) -> None:
        """Give the memory back, so the next lane, or training, has the whole card."""
        self.recorded = {}
        del self.cache, self.tokens, self.pos, self.luck
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- the model's own layers ----

    def _qkv(self, attn, x, cos, sin):
        b, t, _ = x.shape
        q = attn.q_norm(attn.q_proj(x).view(b, t, self.heads, self.dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(b, t, self.kv_heads, self.dim)).transpose(1, 2)
        v = attn.v_proj(x).view(b, t, self.kv_heads, self.dim).transpose(1, 2)
        return rotate(q, cos, sin), rotate(k, cos, sin), v

    def _mlp(self, index: int, layer, x):
        out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(x)) * layer.mlp.up_proj(x))
        if self.steer is not None and index in self.parts:
            gate, experts = self.parts[index]
            pick = (x.float() @ gate).argmax(-1, keepdim=True)
            for k, (g, u, d) in enumerate(experts, start=1):  # expert 0 = "none" adds nothing
                out = out + (F.silu(x @ g) * (x @ u)) @ d * (pick == k)
        return out

    def _cast_experts(self) -> None:
        """The experts in the model's number format, transposed once per run instead of once per token."""
        if self.steer is None:
            return
        self.parts = {l: (self.steer.gate[l].float().T, [tuple(e[n][k].T.to(self.dtype) for n in ("gate", "up", "down"))
                                                        for k in range(len(self.steer.classes) - 1)])
                      for l, e in self.steer.experts.items()}

    def _read_prompts(self, texts: list[list[int]], slots: list[int]):
        """Read texts together (padded on the right), fill their cache rows, return the next-token scores."""
        lengths = torch.tensor([len(x) for x in texts], device=self.device)
        width = int(lengths.max())
        ids = torch.zeros((len(texts), width), dtype=torch.long)
        for i, text in enumerate(texts):
            ids[i, :len(text)] = torch.tensor(text)
        x, rows = self.model.model.embed_tokens(ids.to(self.device)), torch.tensor(slots, device=self.device)
        cos, sin = self.cos[:width], self.sin[:width]
        repeat = self.heads // self.kv_heads
        for i, layer in enumerate(self.layers):
            q, k, v = self._qkv(layer.self_attn, layer.input_layernorm(x), cos, sin)
            keys, values = self.cache[i]
            keys[rows, :, :width], values[rows, :, :width] = k, v
            a = F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1), is_causal=True)
            x = x + layer.self_attn.o_proj(a.transpose(1, 2).reshape(len(texts), width, -1))
            x = x + self._mlp(i, layer, layer.post_attention_layernorm(x))
        last = x[torch.arange(len(texts), device=self.device), lengths - 1]
        return self.model.lm_head(self.model.model.norm(last))

    def _step(self, n: int, reach: int):
        """Read the last token of rows 0..n-1; return their next-token scores."""
        pos = self.pos[:n]
        x = self.model.model.embed_tokens(self.tokens[:n])[:, None]
        cos, sin = self.cos[pos][:, None, None], self.sin[pos][:, None, None]
        rows = torch.arange(n, device=self.device)
        seen = (torch.arange(reach, device=self.device) <= pos[:, None])[:, None, None]
        groups = self.heads // self.kv_heads
        for i, layer in enumerate(self.layers):
            q, k, v = self._qkv(layer.self_attn, layer.input_layernorm(x), cos, sin)
            keys, values = self.cache[i]
            keys[rows, :, pos], values[rows, :, pos] = k[:, :, 0], v[:, :, 0]
            # The query heads that share one key/value head become that head's query rows: no copies of the cache.
            a = F.scaled_dot_product_attention(q.reshape(n, self.kv_heads, groups, self.dim), keys[:n, :, :reach],
                                               values[:n, :, :reach], attn_mask=seen)
            x = x + layer.self_attn.o_proj(a.reshape(n, 1, -1))
            x = x + self._mlp(i, layer, layer.post_attention_layernorm(x))
        return self.model.lm_head(self.model.model.norm(x[:, 0]))

    def _advance(self, n: int, reach: int, knobs) -> None:
        """Write one token in rows 0..n-1, all in place, so the same recorded operations work for every token."""
        rows = torch.arange(n, device=self.device)
        self.tokens[:n] = pick_token(self._step(n, reach), self.luck[rows, self.pos[:n] + 1], *knobs)
        self.pos[:n] += 1

    def _advance_fast(self, n: int, reach: int, knobs) -> None:
        if not self.graphs:
            return self._advance(n, reach, knobs)
        if (n, reach) not in self.recorded:
            graph = torch.cuda.CUDAGraph()
            pool = next(iter(self.recorded.values())).pool() if self.recorded else None
            with torch.cuda.graph(graph, pool=pool):  # records only; nothing is written yet
                self._advance(n, reach, knobs)
            self.recorded[n, reach] = graph
        self.recorded[n, reach].replay()

    # ---- many answers at once ----

    @torch.no_grad()
    def run(self, jobs: list[Job], sampling: dict, is_loop=None, on_done=None) -> list[Job]:
        """Write every job's answer (filled in place). is_loop(tokens) -> True ends an answer that repeats itself;
        on_done(job) is called the moment an answer ends, so it can be saved at once."""
        self.on_done = on_done
        for j in jobs:
            if not j.prompt or len(j.prompt) + 1 >= self.longest:
                raise ValueError(f"a prompt of {len(j.prompt)} tokens does not fit a row of {self.longest}")
        knobs = (float(sampling["temperature"]), int(sampling["top_k"]), float(sampling["top_p"]))
        self._cast_experts()
        left = [j for j in jobs if not j.finish]
        for slots, max_len in self.lanes:
            fits = [j for j in left if len(j.prompt) + len(j.out) + CHECK_EVERY < max_len or max_len == self.longest]
            if fits:
                self._open(slots, max_len)
                try:
                    self._run_lane(fits, knobs, is_loop)
                finally:
                    self._close()
            left = [j for j in left if not j.finish]
        return jobs

    def _run_lane(self, jobs: list[Job], knobs, is_loop) -> None:
        waiting = sorted(jobs, key=lambda j: len(j.prompt) + len(j.out), reverse=True)  # like lengths are read together
        active: list[Job | None] = [None] * self.slots
        sizes = sorted({self.slots, max(1, self.slots // 2), max(1, self.slots // 4)})
        while waiting or any(active):
            self._fill(active, waiting, knobs, is_loop)
            live = self._pack(active)
            if live == 0:
                continue
            n = next(s for s in sizes if s >= live)  # few row counts, so few recorded steps
            self.pos[live:] = 0                      # empty rows write into column 0.. of their own row, never past the end
            longest = max(len(j.prompt) + len(j.out) for j in active[:live])
            steps = max(1, min(CHECK_EVERY, self.max_len - longest))
            reach, written = min(self.max_len, -(-(longest + steps) // ROUND) * ROUND), []
            for _ in range(steps):
                self._advance_fast(n, reach, knobs)
                written.append(self.tokens[:live].clone())
            for row, new in enumerate(torch.stack(written, 1).tolist()):
                self._take(active, row, new, is_loop)

    def _fill(self, active, waiting, knobs, is_loop) -> None:
        while waiting:
            free = [s for s, j in enumerate(active) if j is None]
            if not free:
                return
            count = max(1, min(len(free), PREFILL_TOKENS // (len(waiting[0].prompt) + len(waiting[0].out))))
            group = waiting[:count]
            slots = free[:len(group)]
            del waiting[:count]
            # A parked answer has its last token already: everything before it is read again, then writing goes on.
            scores = self._read_prompts([j.prompt + j.out[:-1] for j in group], slots)
            for j, s in zip(group, slots):
                numbers = np.random.default_rng(j.seed).random(self.longest, dtype=np.float32)
                self.luck[s] = torch.from_numpy(numbers).to(self.device)
                self.pos[s] = len(j.prompt) + len(j.out[:-1])
                active[s] = j
            at = torch.tensor(slots, device=self.device)
            first = pick_token(scores, self.luck[at, self.pos[at]], *knobs).tolist()
            self.tokens[at] = torch.tensor([j.out[-1] if j.out else f for j, f in zip(group, first)], device=self.device)
            for j, s, f in zip(group, slots, first):
                if not j.out:
                    self._take(active, s, [f], is_loop)

    def _pack(self, active) -> int:
        """Move the live rows to the front, so a step never works on empty rows. Returns how many there are."""
        live = [s for s, j in enumerate(active) if j is not None]
        for to, s in enumerate(live):
            if to != s:
                length = len(active[s].prompt) + len(active[s].out)
                for keys, values in self.cache:
                    keys[to, :, :length], values[to, :, :length] = keys[s, :, :length], values[s, :, :length]
                self.tokens[to], self.pos[to], self.luck[to] = self.tokens[s], self.pos[s], self.luck[s]
                active[to], active[s] = active[s], None
        return len(live)

    def _take(self, active, slot: int, new: list[int], is_loop) -> None:
        """Add new tokens to the row's answer; free the row when the answer ends or must be parked for a longer lane."""
        job = active[slot]
        for t in new:
            if t in self.stop:
                job.finish = "stop"
                break
            job.out.append(t)
            if len(job.out) >= job.max_new or len(job.prompt) + len(job.out) >= self.longest:
                job.finish = "length"
                break
        if not job.finish and is_loop is not None and is_loop(job.out):
            job.finish = "loop"
        if job.finish and self.on_done is not None:
            self.on_done(job)
        if job.finish or len(job.prompt) + len(job.out) >= self.max_len:
            active[slot] = None
