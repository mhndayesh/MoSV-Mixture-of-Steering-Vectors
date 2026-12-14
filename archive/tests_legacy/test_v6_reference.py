"""v6: real-author reference judge, AI-habit checks, reference warm-up encoding."""
import json

from mosv import reward_writing as rw


REAL = (
    "It was close on midnight when a man crossed the Place de la Concorde. He walked quickly, his collar up.\n\n"
    "\u201cYou are late,\u201d said the girl. He shrugged and laid the parcel on the table.\n\n"
    "Outside, a cab rattled past, and somewhere a clock struck the hour."
)
SLOP = (
    "**Ending**\n\n"
    "The silence was not empty, but alive. It was *watching*. Not a sound. Not a breath.\n\n"
    "Like a ghost, like a shadow, like a memory, as if the world held its breath, as though time itself had stopped.\n\n"
    "Then.\n\nNothing.\n\nSilence.\n\nWaiting.\n\nThe door. *Open*.\n\nA name.\n\n"
    "\u2026facing the unclaimed corridor waiting..."
)


def test_habit_penalty_separates_real_prose_from_ai_slop():
    real_pen, real_counts, _ = rw.v6_habit_penalty(REAL)
    slop_pen, slop_counts, spans = rw.v6_habit_penalty(SLOP)
    assert real_pen == 0.0
    assert slop_pen >= 2.0
    assert slop_counts.get("broken_tail") == 1 and slop_counts.get("meta_label") == 1
    assert any("not empty" in s.lower() for s in spans)


def test_group_judge_averages_two_reversed_passes(monkeypatch):
    """A judge that always prefers the FIRST shown draft must end up neutral after the reversed second pass."""
    calls = []

    def fake_post(system, user, api_key, max_tokens=420):
        calls.append(user)
        labels = [ln.split()[1].rstrip(">") for ln in user.splitlines() if ln.startswith("<draft ")]
        out = {}
        for pos, lb in enumerate(labels):
            s = 8 - 2 * pos  # pure position bias
            out[lb] = {"why": "x", "rank": pos + 1, "reader": s, "voice": s, "continuity": s, "pacing": s, "task": s,
                       "zones": [s], "contradictions": [], "bad_spans": [], "good_spans": []}
        return out

    monkeypatch.setattr(rw, "_post_v6", fake_post)
    cands = [{"answer": REAL}, {"answer": REAL + " "}, {"answer": REAL + "  "}, {"answer": REAL + "   "}]
    out = rw.score_group_vs_reference("Story Context: x\n\n=== TASK ===\nwrite", cands, REAL, {"zone_mode": "single"},
                                      api_key="sk-test", seed=5)
    assert len(calls) == 2
    # same text in all four slots -> identical averaged rewards once position bias cancels
    assert len({round(o["reward"], 6) for o in out}) == 1
    assert all(o["judge_passes"] == 2 for o in out)
    # the cached prefix (story + reference) is byte-identical across both passes
    assert calls[0].split("<draft")[0] == calls[1].split("<draft")[0]


def test_group_judge_falls_back_when_api_fails(monkeypatch):
    def boom(*a, **k):
        raise ValueError("down")

    monkeypatch.setattr(rw, "_post_v6", boom)
    monkeypatch.setattr(rw.time, "sleep", lambda s: None)
    out = rw.score_group_vs_reference("p", [{"answer": "a"}, {"answer": "b"}], REAL, {"zone_mode": "3zone"}, api_key="sk-test")
    assert all(o["judge_fallback"] for o in out)
    assert all(len(o["zones"]) == 3 for o in out)


def test_out_of_credit_is_raised_not_swallowed(monkeypatch):
    """HTTP 402 must stop training (save + final.gguf), not silently turn into dropped judge groups."""
    import pytest

    def broke(*a, **k):
        raise rw.DeepSeekOutOfCredit("402")

    monkeypatch.setattr(rw, "_post_v6", broke)
    with pytest.raises(rw.DeepSeekOutOfCredit):
        rw.score_group_vs_reference("p", [{"answer": "a"}, {"answer": "b"}], REAL, {}, api_key="sk-test")


def test_reference_mapping_covers_every_prompt_kind():
    from mosv.references_v6 import reference_for

    paras = ["o1", "o2", "m1", "m2", "e1"]
    cands = {"u": {"paras": paras, "ch_num": 2}, "v": {"paras": ["x1", "x2", "x3"], "ch_num": 3}}
    curated = {"u": {"mid_start_p": 2, "end_start_p": 4}, "v": {"mid_start_p": 1, "end_start_p": 2}}
    by_book = {"b": {"CH2": "u", "CH3": "v"}}
    assert reference_for("u_open", cands, curated, by_book) == "o1\n\no2"
    assert reference_for("u_mid", cands, curated, by_book) == "m1\n\nm2"
    assert reference_for("u_end", cands, curated, by_book) == "e1"
    assert reference_for("u_partial_open_mid", cands, curated, by_book) == "o1\n\no2\n\nm1\n\nm2"
    assert reference_for("u_partial_mid_end", cands, curated, by_book) == "m1\n\nm2\n\ne1"
    assert reference_for("u_full", cands, curated, by_book) == "\n\n".join(paras)
    assert reference_for("b_2CH_2_3", cands, curated, by_book) == "\n\n".join(paras) + "\n\n## Chapter 3\n\nx1\n\nx2\n\nx3"
    assert reference_for("missing_open", cands, curated, by_book) is None


def test_rollouts_are_cached_per_wave(tmp_path):
    from mosv.grpo import _append_rollouts

    prompts = [{"id": "p1", "stage_role": "CH_MID", "prompt": "long text"}, {"id": "p2", "stage_role": "CH1_END", "prompt": "x"}]
    outs = [{"answer": f"a{i}", "finish": "stop", "tokens": 3, "prompt": "long text"} for i in range(4)]
    scores = [[{"reward": 1.0}, {"reward": 2.0}], [{"reward": 3.0}, {"reward": 4.0}]]
    path = tmp_path / "rollouts.jsonl"
    _append_rollouts(path, 7, prompts, outs, scores, 2)
    _append_rollouts(path, 8, prompts, outs, scores, 2)
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8 and rows[0]["step"] == 7 and rows[-1]["step"] == 8
    assert rows[2]["prompt_id"] == "p2" and rows[2]["reward"] == 3.0 and rows[2]["answer"] == "a2"
    assert "prompt" not in rows[0]


def test_encode_reference_items_trims_prompt_and_weights_every_answer_token():
    from mosv.grpo import _encode_reference_items

    class Tok:
        def apply_chat_template(self, msgs, **kw):
            return msgs[0]["content"]

        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 50 + 1 for c in text]

    rows = [{"prompt": "p" * 900, "reference": "r" * 100}, {"prompt": "p", "reference": "r" * 2000}]
    pairs, weights = _encode_reference_items(Tok(), 0, rows, budget=1000, weight=0.5)
    assert len(pairs) == 1  # second reference is longer than the budget allows
    p_ids, a_ids = pairs[0]
    assert len(p_ids) + len(a_ids) <= 1000 and a_ids[-1] == 0
    assert weights[0] == [0.5] * len(a_ids)
