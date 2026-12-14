"""End-to-end check of the Qwen4 NVFP4 loader on a tiny random qwen4_moe model (CPU, seconds).

A reference HF model is built with random weights; its routed experts and PLE table are replaced by their NVFP4 / FP8
round-trips, and the checkpoint is written in the RadixArk/ModelOpt layout (model.language_model.* names, per-expert
weight/weight_scale/weight_scale_2/input_scale, PLE split in shards + scalar fp8 scale, vision + MTP keys to skip).
mosv.qwen4.load_qwen4 must reproduce the reference logits, and MoSV expert gradients must match.
"""

import json

import pytest
import torch

transformers = pytest.importorskip("transformers")
mq = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
from safetensors.torch import save_file  # noqa: E402

from mosv.experts_qwen3 import Steer  # noqa: E402
from mosv.nvfp4 import quantize_nvfp4, unpack_nvfp4  # noqa: E402
from mosv.qwen4 import load_qwen4  # noqa: E402
from mosv.self_settle import SettleProbe, choose_layers, discover, select_diverse_layers  # noqa: E402
from mosv.sft_qwen4 import CrossEntropy, forward_hidden, shifted_labels  # noqa: E402


def tiny_config():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    return Qwen4MoeTextConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        vocab_size=256, hc_count=2, hc_lowrank=16, indexer_n_heads=2, indexer_head_dim=16, indexer_budget=8,
        ple_layer_ids=[2], ple_embed_dim=64, heads_per_ngram=2, ngram_vocab_size_base=101,
        make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4, eos_token_id=1, pad_token_id=0,
        max_position_embeddings=512,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 0.25},
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg._attn_implementation = "sdpa"
    ref = mq.Qwen4MoeForCausalLM(cfg).float().eval()
    tensors = {}
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if p.dim() >= 1 and "norm" not in n:
                p.normal_(0, 0.05)
        I = cfg.moe_intermediate_size
        for li, layer in enumerate(ref.model.layers):
            ex = layer.mlp.experts
            for e in range(cfg.num_experts):
                mats = {"gate_proj": ex.gate_up_proj[e, :I], "up_proj": ex.gate_up_proj[e, I:], "down_proj": ex.down_proj[e]}
                for proj, w in mats.items():
                    pk, s, s2 = quantize_nvfp4(w)
                    back = unpack_nvfp4(pk, s, s2, torch.float32)
                    w.copy_(back)  # reference uses exactly the NVFP4 values
                    base = f"model.language_model.layers.{li}.mlp.experts.{e}.{proj}"
                    tensors[base + ".weight"] = pk
                    tensors[base + ".weight_scale"] = s.view(torch.float8_e4m3fn)
                    tensors[base + ".weight_scale_2"] = s2.float()
                    tensors[base + ".input_scale"] = torch.tensor(1.0)
        # PLE table -> fp8 with a scalar scale, split in 4 row shards
        holder = ref.model.layers[1].ple.ple_embedding
        table = holder.ngram_embedding.weight
        scale = float(table.abs().max() / 448.0)
        q = (table / scale).to(torch.float8_e4m3fn)
        table.copy_(q.float() * scale)
        for i, part in enumerate(q.chunk(cfg.split_ngram_parts, 0)):
            tensors[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = part.contiguous()
        tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = torch.tensor(scale)
    for n, t in ref.state_dict().items():
        if ".mlp.experts." in n or "ngram_embedding.weight" in n:
            continue
        key = "lm_head.weight" if n == "lm_head.weight" else n.replace("model.", "model.language_model.", 1)
        tensors[key] = t.detach().clone().contiguous()
    tensors["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(4, 4)  # must be skipped
    tensors["mtp.layers.0.mlp.gate.weight"] = torch.zeros(4, 4)

    d = tmp_path_factory.mktemp("tiny_qwen4_nvfp4")
    keys = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": keys[: len(keys) // 2], "model-00002-of-00002.safetensors": keys[len(keys) // 2:]}
    weight_map = {}
    for fn, ks in shards.items():
        save_file({k: tensors[k] for k in ks}, str(d / fn))
        weight_map.update({k: fn for k in ks})
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    cfg.save_pretrained(str(d))
    (d / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION",
                                                                         "quantized_layers": {"x": {"quant_algo": "NVFP4"}}}}))
    model, _ = load_qwen4(str(d), device="cpu", experts_impl="torch", dtype=torch.float32, verbose=False, tokenizer=False)
    return ref, model, cfg


def test_loader_reproduces_reference_logits(tiny):
    ref, model, cfg = tiny
    torch.manual_seed(3)
    ids = torch.randint(2, cfg.vocab_size, (1, 40))
    with torch.no_grad():
        a = ref(input_ids=ids, use_cache=False).logits
        b = model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(a, b, atol=2e-4, rtol=1e-3), float((a - b).abs().max())
    assert all(not p.requires_grad for p in model.parameters())


def test_mosv_expert_gradients_match_reference(tiny):
    ref, model, cfg = tiny
    ids = torch.randint(2, cfg.vocab_size, (30,))
    grads = []
    for m in (ref, model):
        steer = Steer(["none", "story"], cfg.hidden_size, "cpu", ff=16, layers=(2, 3), seed=7, force_expert=1)
        with torch.no_grad():
            torch.manual_seed(11)  # identical expert weights for both models
            for parts in steer.experts.values():
                parts["down"].normal_(0, 0.02)
        steer.attach(m)
        h = forward_hidden(m, ids)
        loss, n = CrossEntropy("chunked", chunk=7).backward(h, m.lm_head.weight, shifted_labels(ids, 10))
        assert n == 20  # answer tokens 10..29, predicted from positions 9..28
        grads.append(torch.cat([p.grad.flatten() for p in steer.parameters()]))
        for hk in steer.hooks:
            hk.remove()
        for p in m.parameters():
            p.grad = None
    assert torch.allclose(grads[0], grads[1], atol=1e-5, rtol=1e-3)


def test_no_graph_before_first_expert_layer(tiny):
    _, model, cfg = tiny
    seen = {}
    hooks = [layer.register_forward_hook(lambda m, a, o, i=i: seen.__setitem__(i, o.requires_grad))
             for i, layer in enumerate(model.model.layers)]
    steer = Steer(["none", "story"], cfg.hidden_size, "cpu", ff=16, layers=(2,), seed=0, force_expert=1)
    steer.attach(model)
    forward_hidden(model, torch.randint(2, cfg.vocab_size, (12,)))
    for h in hooks + steer.hooks:
        h.remove()
    assert seen == {0: False, 1: False, 2: True, 3: True}


def test_self_settle_discovery_and_choice(tiny):
    _, model, cfg = tiny
    torch.manual_seed(0)
    items = [(torch.randint(2, cfg.vocab_size, (24,)), 8) for _ in range(6)]
    ce = CrossEntropy("chunked")

    def loss_fn(m, item):
        ids, plen = item
        return ce.backward(forward_hidden(m, ids), m.lm_head.weight, shifted_labels(ids, plen))

    probe = SettleProbe(model, cfg.hidden_size, ff=8, device="cpu", seed=0)
    gates, eff = discover(model, probe, [items[:3], items[3:]], loss_fn, steps=4, log=lambda *_: None)
    probe.remove()
    assert len(gates) == len(eff) == cfg.num_hidden_layers and all(0 < g < 1 for g in gates)
    assert select_diverse_layers([0.1, 0.9, 0.8, 0.7, 0.2], k=2, min_gap=2) == [1, 3]
    audit = [{"layer": i, "min_acc": a} for i, a in enumerate([0.99, 0.5, 0.99, 0.99])]
    assert choose_layers([0.9, 0.95, 0.5, 0.4], audit, k=2, min_gap=1, min_layer=0, acc_floor=0.85) == [0, 2]
