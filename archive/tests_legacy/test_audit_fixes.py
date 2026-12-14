"""Regression tests for the 2026-12-08 training, reward, sampling, and evaluation audit fixes."""
from __future__ import annotations

import json
import pytest
import torch
from transformers import Adafactor

from mosv.core import recommended_sampling
from mosv.eqbench_eval import bootstrap_ci, parse_scores
from mosv.experts_qwen3 import Steer
from mosv.full_sft_2gpu import KahanAdafactor, apply_wiseft_cpu
from mosv.grpo import _encode_scored_groups, _sample_stratified, load_or_project_router, parse_args as grpo_parse_args
from mosv.llama import is_loop
from mosv.reward_writing import (
    LOCAL_JUDGE_GGUF,
    LOCAL_JUDGE_MODEL_KEY,
    _num,
    build_qwen4_rocm_cmd,
    clean_rocm_server_env,
    compute_v5_reader_reward,
    deepseek_url_and_model,
    programmatic_penalty,
    split_text_zones,
    span_token_weights,
    trim_prompt_for_judge,
    zone_span_token_weights,
)
from mosv.router import tokenize_rows
from mosv.router_creative import CLASSES as CREATIVE_4CAT, make_creative_row, narration_pov, tag_rl_prompt


def test_kahan_adafactor_prevents_bf16_underflow():
    torch.manual_seed(7)
    init = (torch.randn(256, 256) * 0.05).to(torch.bfloat16)

    w_fp32 = torch.nn.Parameter(init.float().clone())
    w_kahan = torch.nn.Parameter(init.clone())
    w_plain = torch.nn.Parameter(init.clone())

    opt_fp32 = Adafactor([w_fp32], lr=1.5e-5, relative_step=False, scale_parameter=False, warmup_init=False)
    opt_kahan = KahanAdafactor([w_kahan], lr=1.5e-5)
    opt_plain = Adafactor([w_plain], lr=1.5e-5, relative_step=False, scale_parameter=False, warmup_init=False)

    for step in range(25):
        torch.manual_seed(100 + step)
        # Consistent signal + small noise: plain bf16 underflows every single step, while Kahan accumulates
        g = (torch.full_like(w_fp32, 1e-3) + torch.randn_like(w_fp32) * 2e-4).to(torch.bfloat16)
        w_fp32.grad = g.float()
        w_kahan.grad = g.clone()
        w_plain.grad = g.clone()
        opt_fp32.step()
        opt_kahan.step()
        opt_plain.step()
        opt_fp32.zero_grad()

    fp32_as_bf16 = w_fp32.detach().to(torch.bfloat16)
    err_kahan = (w_kahan.float() - w_fp32.detach()).abs().mean().item()
    err_plain = (w_plain.float() - w_fp32.detach()).abs().mean().item()
    changed_fp32 = (fp32_as_bf16 != init).float().mean().item()
    changed_kahan = (w_kahan != init).float().mean().item()
    changed_plain = (w_plain != init).float().mean().item()

    err_master = (w_kahan.float() + opt_kahan.comp[w_kahan].float() - w_fp32.detach()).abs().mean().item()
    assert changed_fp32 > 0.85
    assert changed_kahan > 0.85
    assert changed_plain < 0.25
    assert err_kahan < err_plain * 0.25
    assert err_master < 1e-5


def test_span_token_weights_respects_zero_and_negative_advantage():
    text = "He tapped the rusted bolt. The tension was palpable."
    offsets = [(0, 2), (3, 9), (10, 13), (14, 20), (21, 26), (27, 30), (31, 38), (39, 42), (43, 52)]

    # Zero advantage (ties) -> strictly all zeros
    w0 = span_token_weights(text, offsets, base_adv=0.0, good_spans=["tapped the rusted bolt"])
    assert all(v == 0.0 for v in w0)

    # Negative advantage -> good_spans must NOT be pushed positively
    w_neg = span_token_weights(text, offsets, base_adv=-1.0, good_spans=["tapped the rusted bolt"])
    assert all(v <= 0.0 for v in w_neg)


class _DummyTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 100 + 1 for c in s[:16]]

    def __call__(self, s, add_special_tokens=False, return_offsets_mapping=True):
        words = s.split()
        ids, offs, pos = [], [], 0
        for w in words:
            idx = s.find(w, pos)
            ids.append(len(w) + 10)
            offs.append((idx, idx + len(w)))
            pos = idx + len(w)
        return {"input_ids": ids, "offset_mapping": offs}


def test_encode_scored_groups_drops_fallbacks_and_ties():
    tok = _DummyTok()
    prompts = [{"id": "p1", "prompt": "Write"}, {"id": "p2", "prompt": "Write2"}]
    outs = [
        {"prompt": "Write", "answer": "draft one text", "finish": "stop"},
        {"prompt": "Write", "answer": "draft two text", "finish": "stop"},
        {"prompt": "Write2", "answer": "draft three text", "finish": "stop"},
        {"prompt": "Write2", "answer": "draft four text", "finish": "stop"},
    ]
    grouped_scores = [
        [{"reward": 5.0, "judge_fallback": True}, {"reward": 5.0, "judge_fallback": True}],
        [{"reward": 6.0, "note": "tie"}, {"reward": 6.0, "note": "tie"}],
    ]
    pairs, weights, _, dropped = _encode_scored_groups(tok, 999, prompts, outs, grouped_scores, 2, 512)
    assert dropped == 1
    assert pairs == []
    assert weights == []


def test_recommended_sampling_fixes_greedy_base_config(tmp_path):
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 151643, "do_sample": False, "eos_token_id": 151643}),
        encoding="utf-8",
    )
    s = recommended_sampling(tmp_path)
    assert s["temperature"] == 0.7
    assert s["top_k"] == 20
    assert s["top_p"] == 0.8


def test_short_and_long_loop_detection_and_score_parser():
    normal = ("A quiet rain fell across the courtyard while the watchman trimmed his lamp. " * 15)[:1800]
    assert not is_loop(normal)
    short_loop = "Intro paragraph.\n" + ("I was given a sword too sharp and a shield too heavy. " * 28)
    assert is_loop(short_loop)

    assert _num("8.5/10") == 8.5
    sc = parse_scores("Analysis...\n**Meandering**: 4\n**Weak Dialogue** - 6.5", ["Meandering", "Weak Dialogue"])
    assert sc == {"Meandering": 4.0, "Weak Dialogue": 6.5}
    lo, hi = bootstrap_ci([2.0, 3.0, 2.5, 4.0])
    assert lo > 0.0 and hi >= lo


def test_local_judge_url_routing_and_wiseft_blend(tmp_path):
    url, model = deepseek_url_and_model("http://127.0.0.1:8199/v1/chat/completions", "local")
    assert url == "http://127.0.0.1:8199/v1/chat/completions"
    assert model == LOCAL_JUDGE_MODEL_KEY
    assert "Qwen4-35B-A3B" in LOCAL_JUDGE_GGUF.name
    assert "Qwen3.6" not in str(LOCAL_JUDGE_GGUF)

    cmd = build_qwen4_rocm_cmd(port=8199, slots=4)
    assert "--override-tensor" in cmd
    assert cmd[cmd.index("--override-tensor") + 1] == "per_layer_token_embd.weight=CPU"
    assert cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert cmd[cmd.index("--cache-type-v") + 1] == "q8_0"
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "0"
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "999"
    assert cmd[cmd.index("--ctx-size") + 1] == "98304"
    assert cmd[cmd.index("--parallel") + 1] == "4"
    assert cmd[cmd.index("--threads") + 1] == "16"
    assert cmd[cmd.index("--threads-batch") + 1] == "24"
    assert cmd[cmd.index("--tensor-split") + 1] == "60,40"
    assert "--load-mode" in cmd and cmd[cmd.index("--load-mode") + 1] == "none"
    assert "--flash-attn" in cmd
    assert "--kv-unified" not in cmd
    assert "--mmproj" not in cmd

    sub_env = clean_rocm_server_env(
        tmp_path, tmp_path, {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1", "PATH": "C:/Windows"}
    )
    assert "HIP_VISIBLE_DEVICES" not in sub_env and "CUDA_VISIBLE_DEVICES" not in sub_env

    p_f = tmp_path / "p.jsonl"
    p_f.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    args = grpo_parse_args(["--run", "r1", "--prompts", str(p_f), "--judge", "local"])
    assert args.judge == "local"
    assert args.torch_hip == "0"

    class _Mini(torch.nn.Module):
        def __init__(self, val: float):
            super().__init__()
            self.embed_tokens = torch.nn.Linear(4, 4, bias=False)
            self.block = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.embed_tokens.weight.fill_(val)
                self.block.weight.fill_(val)

    base_m = _Mini(1.0)
    sft_m = _Mini(5.0)
    apply_wiseft_cpu(sft_m, base_m, alpha=0.25, keep_embed_base=True)
    assert torch.allclose(sft_m.embed_tokens.weight, torch.ones_like(sft_m.embed_tokens.weight))
    assert torch.allclose(sft_m.block.weight, torch.full_like(sft_m.block.weight, 2.0))


def test_router_projection_rejects_coding_router_for_story(tmp_path):
    bad_router = tmp_path / "coding_router.pt"
    torch.save(
        {
            "model": "qwen4b",
            "layers": [9, 18, 27],
            "classes": ["none", "debugging", "system_design"],
            "gate": {l: torch.randn(3, 64) for l in (9, 18, 27)},
        },
        bad_router,
    )
    steer = Steer(["none", "story"], width=64, device="cpu", ff=16, layers=(9, 18, 27))
    with pytest.raises(SystemExit, match="Refusing to project non-creative router"):
        load_or_project_router(torch, bad_router, steer, "qwen4b")

    good_router = tmp_path / "creative_router.pt"
    torch.save(
        {
            "model": "qwen4b",
            "layers": [9, 18, 27],
            "classes": ["none", "prose", "character_dialogue"],
            "gate": {l: torch.ones(3, 64) for l in (9, 18, 27)},
        },
        good_router,
    )
    load_or_project_router(torch, good_router, steer, "qwen4b")
    assert torch.allclose(steer.gate[9][1], torch.ones(64))

    import random
    rows = [{"prompt": f"a{i}", "category": "a"} for i in range(50)] + [
        {"prompt": f"b{i}", "category": "b"} for i in range(10)
    ]
    picked = _sample_stratified(rows, 16, random.Random(7))
    assert sum(r["category"] == "a" for r in picked) == 8
    assert sum(r["category"] == "b" for r in picked) == 8


def test_router_creative_pov_and_token_span_labeling():
    fp_story = (
        "I walked down the wet alley clutching my coat against the cold wind. \"Stop right there,\" she shouted. "
        "I froze by the brick wall, my heart pounding while I looked for any dark doorway or fire escape. "
        "I knew my luck had finally run out in this city, and I had nobody to blame but myself for trusting "
        "the courier after I saw my own name written on the ledger."
    )
    tp_story = (
        "Marcus walked down the wet alley clutching his coat against the cold wind. \"I won't wait forever,\" Elena shouted. "
        "He froze by the brick wall, his fingers tightening on the brass key while she stepped closer through the fog. "
        "They stood in silence under the flickering streetlamp until he finally nodded to her and placed his lantern "
        "beside their rusted iron gate before she turned away."
    )
    assert narration_pov(fp_story) == "first_person"
    assert narration_pov(tp_story) == "third_person_narrative"

    row = make_creative_row("Write a first-person noir scene.", fp_story, "first_person")
    assert row["label"] == "first_person"
    assert row["dialogue_spans"] is True
    assert row["answer_only"] is False

    tok = _DummyTok()
    encoded = tokenize_rows(tok, [row], CREATIVE_4CAT)
    assert len(encoded) == 1
    base_idx, _p_ids, _a_ids, ans_lbls, ans_only = encoded[0]
    assert base_idx == CREATIVE_4CAT.index("first_person")
    assert ans_only is False
    # Quoted tokens ("Stop right there,") get class 'dialogue' (index 1), outside tokens get 'first_person' (index 2)
    assert CREATIVE_4CAT.index("dialogue") in ans_lbls
    assert CREATIVE_4CAT.index("first_person") in ans_lbls

    assert tag_rl_prompt({"prompt": "Write a screenplay scene with fast banter.", "task_type": "other"}) == "dialogue"
    assert tag_rl_prompt({"prompt": "Write a diary entry from a lighthouse keeper.", "task_type": "other"}) == "first_person"


def test_v5_multi_zone_anti_slump_weights_and_prompt_trimmer(tmp_path):
    assert compute_v5_reader_reward([5, 5, 5, 5, 5, 5]) == 10.0
    assert compute_v5_reader_reward([1, 1, 1, 1, 1, 1]) == 0.0
    assert compute_v5_reader_reward([3, 3, 3, 3, 3, 3], judge_penalty=0.5) == 4.5

    # Missing ## Chapter heading in 4zone_2ch gets deterministic penalty
    p_no_break = programmatic_penalty("Write 2 chapters", "A calm short passage without chapter breaks. " * 25, "stop", "4zone_2ch")
    p_with_break = programmatic_penalty("Write 2 chapters", "First part.\n\n## Chapter 2\n\nSecond part. " * 25, "stop", "4zone_2ch")
    assert p_no_break > p_with_break

    # Long prefix trimmer preserves Story Context header + === TASK === while bounding middle prose
    huge_p = "Story Context: A detective on a flooded coast.\n\n=== PRECEDING CHAPTER ===\n" + ("word " * 5000) + "\n\n=== TASK ===\nWrite Chapter 2."
    trimmed = trim_prompt_for_judge(huge_p, max_context_words=400)
    assert "Story Context: A detective on a flooded coast." in trimmed
    assert "=== TASK ===\nWrite Chapter 2." in trimmed
    assert len(trimmed.split()) < 600

    # 3-zone anti-slump credit: strong opening (+1.0), sagging middle (-1.0), neutral end (0.0)
    sec1 = ("The lantern swung over black tidewater as Mara unlatched the iron gate. " * 6).strip()
    sec2 = ("Meanwhile things continued slowly in the room for quite some time without much happening. " * 12).strip()
    sec3 = ("At midnight the telegraph key clicked three sharp warnings and fell silent forever. " * 6).strip()
    draft = f"{sec1}\n\n{sec2}\n\n{sec3}"
    zones = split_text_zones(draft, "3zone")
    assert len(zones) == 3 and zones[0][0] == 0 and zones[-1][1] == len(draft)

    tok = _DummyTok()
    enc = tok(draft, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    w = zone_span_token_weights(
        draft, offsets, overall_adv=0.2, zone_advs=[1.0, -1.0, 0.5], zone_mode="3zone",
        good_spans=["Mara unlatched the iron gate", "things continued slowly"],
        bad_spans=["without much happening"],
    )
    assert w[2] > 0.0  # Opening token reinforced
    # Middle tokens get negative gradient; even a quoted "good_span" inside a losing (-1.0) middle zone is NOT boosted positive!
    mid_indices = [i for i, (a, b) in enumerate(offsets) if zones[1][0] <= (a + b) // 2 < zones[1][1]]
    assert all(w[i] < 0.0 for i in mid_indices)

    # _encode_scored_groups keeps overall-reward ties when per-zone scores oppose ([5, 2, 3] vs [2, 5, 3])
    prompts = [{"id": "p1", "prompt": "Write full chapter"}]
    outs = [
        {"id": "p1", "prompt": "Write full chapter", "answer": draft, "finish": "stop"},
        {"id": "p1", "prompt": "Write full chapter", "answer": draft, "finish": "stop"},
    ]
    grouped_scores = [[
        {"reward": 6.0, "zones": [5.0, 2.0, 3.0], "zone_mode": "3zone", "good_spans": [], "bad_spans": []},
        {"reward": 6.0, "zones": [2.0, 5.0, 3.0], "zone_mode": "3zone", "good_spans": [], "bad_spans": []},
    ]]
    pairs, tws, _, n_fb = _encode_scored_groups(tok, 999, prompts, outs, grouped_scores, group_size=2, chunk_tokens=8192)
    assert n_fb == 0 and len(pairs) == 2
    assert tws[0][0] > 0.0 and tws[1][0] < 0.0  # Draft 0 wins opening, Draft 1 loses opening

    p_f = tmp_path / "s1.jsonl"
    p_f.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    args = grpo_parse_args(["--run", "v5", "--prompts", str(p_f), "--ff", "256", "--stage2-prompts", str(p_f), "--kv-type", "q4_0"])
    assert args.ff == 256 and args.kv_type == "q4_0" and args.stage2_start_step == 13
