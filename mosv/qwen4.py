"""Qwen4-35B-A3B (qwen4_moe) text model for MoSV training: NVFP4 experts kept packed, n-gram table in FP8, no vision/MTP.

    model, tok = load_qwen4("RadixArk/Qwen4-35B-A3B-NVFP4", device="cuda")
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state   # [B, T, 2048] after the hyper-connection mixer
    logits = model.lm_head(h)

What this loader does that `from_pretrained` does not:
  * builds only the text decoder (Qwen4MoeForCausalLM) on the meta device, then streams tensors shard by shard straight to
    the GPU (host RAM stays low; vision tower and MTP layer are never materialised);
  * replaces each layer's `mlp.experts` with mosv.nvfp4.NVFP4Experts (4-bit in VRAM, W4A16 Triton GEMMs, trainable
    backward) when the checkpoint is ModelOpt NVFP4; BF16 checkpoints (Qwen/Qwen4-35B-A3B) load into the stock module;
  * keeps the 20B-parameter PLE n-gram table as FP8 bytes (FP8Embedding) on `ple_device` and decodes only the looked-up rows;
  * freezes every base parameter (requires_grad=False), so autograd records nothing before the first MoSV expert layer.

Layer facts (verified from config + GGUF): 40 layers, pattern [GDN, GDN, GDN, QSA] x 10, hidden 2048, 4 hyper-connection
streams, 256 experts x ff 512 (top-8) + shared ff 512, PLE at layer index 1, vocab 248,320.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import nn

from mosv.nvfp4 import NVFP4Experts, as_u8, decode_e4m3

EXPERT_KEY = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$")
PLE_SHARD_KEY = re.compile(r"^(model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
SKIP = (re.compile(r"^model\.visual\."), re.compile(r"^mtp\."), re.compile(r"^model\.mtp\."))


class FP8Embedding(nn.Module):
    """Embedding table stored as fp8-e4m3 bytes with one scalar scale; only looked-up rows are decoded to bf16."""

    def __init__(self, weight_u8: torch.Tensor, scale: float, dtype=torch.bfloat16):
        super().__init__()
        self.register_buffer("weight_u8", weight_u8, persistent=False)
        self.scale, self.dtype = float(scale), dtype
        self.num_embeddings, self.embedding_dim = weight_u8.shape

    @property
    def weight(self):  # HF NGramEmbedding reads `.weight.device` to place the ids
        return self.weight_u8

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.weight_u8[ids.to(self.weight_u8.device)]
        try:
            vals = rows.view(torch.float8_e4m3fn).to(torch.float32)
        except (RuntimeError, TypeError):
            vals = decode_e4m3(rows)
        return (vals * self.scale).to(self.dtype)

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}, fp8 scale={self.scale:.3e}, device={self.weight_u8.device}"


def load_tokenizer(path: str | Path):
    """Qwen4 ships a tiktoken tokenizer plus an HF-compatible copy in tokenizer-compat/; try the plain one first."""
    from transformers import AutoTokenizer

    p = Path(path)
    errors = []
    for kw in ({}, {"trust_remote_code": True}):
        for sub in ("", "tokenizer-compat"):
            try:
                tok = AutoTokenizer.from_pretrained(str(p / sub) if sub else str(p), **kw)
                if not getattr(tok, "chat_template", None):
                    for cand in (p / "chat_template.jinja", p / "tokenizer-compat" / "chat_template.jinja"):
                        if cand.exists():
                            tok.chat_template = cand.read_text(encoding="utf-8")
                            break
                if not getattr(tok, "chat_template", None):
                    try:
                        from huggingface_hub import hf_hub_download

                        tpl = hf_hub_download("Qwen/Qwen4-35B-A3B", "chat_template.jinja")
                        tok.chat_template = Path(tpl).read_text(encoding="utf-8")
                    except Exception:  # noqa: BLE001
                        tok.chat_template = (
                            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
                        )
                return tok
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{sub or '.'} {kw}: {type(exc).__name__}: {exc}"[:200])
    raise RuntimeError("could not load the Qwen4 tokenizer:\n" + "\n".join(errors))


def resolve(path_or_repo: str, download: bool = True) -> Path:
    p = Path(path_or_repo)
    if p.exists():
        return p
    if not download:
        raise FileNotFoundError(path_or_repo)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path_or_repo, allow_patterns=["*.json", "*.safetensors", "*.py", "*.model", "*.jinja",
                                                                "*.txt", "tokenizer-compat/*"]))


def text_config(path: Path, attn: str = "sdpa"):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(path), trust_remote_code=False)
    tcfg = getattr(cfg, "text_config", cfg)
    tcfg._attn_implementation = attn
    tcfg.use_cache = False
    return tcfg


def is_nvfp4(path: Path) -> bool:
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    q = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {}
    if (path / "hf_quant_config.json").exists():
        q = q or json.loads((path / "hf_quant_config.json").read_text(encoding="utf-8")).get("quantization", {})
    return "NVFP4" in json.dumps(q).upper() or "nvfp4" in json.dumps(q)


def _rename(key: str) -> str:
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model."):]
    return key


def _set_tensor(model: nn.Module, name: str, t: torch.Tensor, device, dtype) -> None:
    *path, leaf = name.split(".")
    mod = model
    for part in path:
        mod = getattr(mod, part)
    # Floating tensors: fp32 stays fp32 (as stored), everything else becomes `dtype`; integer tensors keep their type.
    want = t.dtype if (not t.dtype.is_floating_point or t.dtype == torch.float32) else dtype
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(t.to(device=device, dtype=want), requires_grad=False)
    elif leaf in mod._buffers:
        old = mod._buffers[leaf]
        mod._buffers[leaf] = t.to(device=device, dtype=old.dtype if old is not None else t.dtype)
    else:
        raise KeyError(f"{name}: no parameter or buffer {leaf!r} on {type(mod).__name__}")


def build_empty(tcfg, nvfp4: bool, device, experts_impl: str | None):
    """Text model with parameters on meta (buffers real), experts swapped for NVFP4Experts when needed."""
    from accelerate import init_empty_weights
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForCausalLM(tcfg)
    if nvfp4:
        for layer in model.model.layers:
            layer.mlp.experts = NVFP4Experts(tcfg.num_experts, tcfg.hidden_size, tcfg.moe_intermediate_size, device=device,
                                             impl=experts_impl)
    return model


@torch.no_grad()
def load_qwen4(path_or_repo: str, device: str = "cuda", ple_device: str | None = None, attn: str = "sdpa",
               experts_impl: str | None = None, dtype=torch.bfloat16, verbose: bool = True, tokenizer: bool = True):
    """Load the Qwen4 MoE text model for frozen-base MoSV training. Returns (model, tokenizer)."""
    from safetensors import safe_open

    path = resolve(path_or_repo)
    tcfg = text_config(path, attn)
    nvfp4 = is_nvfp4(path)
    ple_device = ple_device or device
    model = build_empty(tcfg, nvfp4, device, experts_impl)

    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(index.values()))
    ple_parts: dict[str, dict[int, torch.Tensor]] = {}
    ple_scale: dict[str, float] = {}
    n_loaded = n_skipped = 0
    pending: dict = {}
    for si, shard in enumerate(shards):
        with safe_open(str(path / shard), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                key = _rename(raw_key)
                if any(p.match(raw_key) or p.match(key) for p in SKIP):
                    n_skipped += 1
                    continue
                m = EXPERT_KEY.match(key)
                if m and nvfp4:
                    continue  # experts are gathered per (layer, expert, proj) below
                m = PLE_SHARD_KEY.match(key)
                if m:
                    ple_parts.setdefault(m.group(1), {})[int(m.group(2))] = f.get_tensor(raw_key)
                    continue
                if key.endswith("ngram_embedding.weight_scale"):
                    ple_scale[key[: -len(".weight_scale")]] = float(f.get_tensor(raw_key).float().reshape(-1)[0])
                    continue
                if key.endswith("ngram_embedding.weight"):  # unsplit table (BF16 checkpoints)
                    ple_parts.setdefault(key[: -len(".weight")], {})[0] = f.get_tensor(raw_key)
                    continue
                _set_tensor(model, key, f.get_tensor(raw_key), device, dtype)
                n_loaded += 1
            if nvfp4:
                _load_experts_from(f, model, pending)
        if verbose:
            print(f"[qwen4] shard {si + 1}/{len(shards)} {shard} loaded", flush=True)

    for prefix, parts in ple_parts.items():
        table = torch.cat([parts[i] for i in sorted(parts)], 0)
        holder = model.get_submodule(prefix.rsplit(".", 1)[0])
        want_rows = holder.ngram_embedding.num_embeddings
        if table.shape[0] != want_rows:
            raise ValueError(f"{prefix}: {table.shape[0]} rows in checkpoint, model expects {want_rows}")
        if prefix in ple_scale:  # FP8 table
            holder.ngram_embedding = FP8Embedding(as_u8(table).to(ple_device), ple_scale[prefix], dtype)
        else:
            emb = nn.Embedding(table.shape[0], table.shape[1], device=ple_device, dtype=dtype)
            emb.weight.data.copy_(table.to(ple_device, dtype))
            emb.weight.requires_grad_(False)
            holder.ngram_embedding = emb
        del table, parts

    # Buffers built at construction (rotary inv_freq, n-gram hash constants not in the checkpoint) live on CPU: move them.
    for mod in model.modules():
        if isinstance(mod, (FP8Embedding, NVFP4Experts)):
            continue
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != "meta" and str(buf.device) != str(torch.device(device)):
                mod._buffers[bname] = buf.to(device)
    if pending:
        raise RuntimeError(f"{len(pending)} incomplete NVFP4 expert triples, e.g. {list(pending)[:4]}")
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    missing += [n for n, b in model.named_buffers() if b is not None and b.device.type == "meta"]
    if nvfp4:
        missing += [f"model.layers.{i}.mlp.experts ({layer.mlp.experts.missing()} slots)"
                    for i, layer in enumerate(model.model.layers) if layer.mlp.experts.missing()]
    if missing:
        raise RuntimeError(f"{len(missing)} tensors not found in checkpoint, e.g. {missing[:8]}")

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if verbose:
        n_bytes = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()) if t.device.type == "cuda")
        print(f"[qwen4] {n_loaded} tensors + {'NVFP4' if nvfp4 else 'BF16'} experts; skipped {n_skipped} (vision/MTP); "
              f"{n_bytes / 2**30:.1f} GiB on GPU", flush=True)
    return model, (load_tokenizer(path) if tokenizer else None)


def _load_experts_from(f, model, pending: dict) -> None:
    """Load every complete (layer, expert, proj) NVFP4 triple; partial triples wait in `pending` for the next shard."""
    for raw_key in f.keys():
        m = EXPERT_KEY.match(_rename(raw_key))
        if m and m.group(4) != "input_scale":
            pending.setdefault((int(m.group(1)), int(m.group(2)), m.group(3)), {})[m.group(4)] = f.get_tensor(raw_key)
    for (li, e, proj), parts in list(pending.items()):
        if {"weight", "weight_scale", "weight_scale_2"} <= set(parts):
            model.model.layers[li].mlp.experts.load_expert(e, proj, parts["weight"], parts["weight_scale"], parts["weight_scale_2"])
            del pending[(li, e, proj)]


def layer_types(model) -> list[str]:
    return list(model.config.layer_types)


def moe_input_hooks(model, layers, store: dict, max_tokens: int | None = None) -> list:
    """Capture each chosen layer's MoE input (what the router sees) into store[layer] (float32, CPU)."""
    def mk(li):
        def hook(_m, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            if max_tokens and x.shape[0] > max_tokens:
                x = x[torch.linspace(0, x.shape[0] - 1, max_tokens, device=x.device).long()]
            store.setdefault(li, []).append(x.float().cpu())
        return hook
    return [model.model.layers[li].mlp.register_forward_pre_hook(mk(li)) for li in layers]
