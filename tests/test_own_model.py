"""Tests for making a model with your own topics: the topics file, the model config, the answer filter, the report.

Run (repo root):  python -m pytest -q      (no GPU, no API call)
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mosv import build, compare, make_answers, topics
from mosv.router import everyday_texts

ROOT = Path(__file__).resolve().parents[1]
TOPIC = '[topics.cooking]\nrules = "- Give amounts."\nchecks = ["Amounts?"]\nguards = ["On topic?"]\n'


def test_a_topic_needs_rules_checks_and_guards_and_a_free_name():
    assert topics.parse(TOPIC)["cooking"] == {"guide": "- Give amounts.", "checks": ["Amounts?"], "guards": ["On topic?"]}
    for text, taken in ((TOPIC.replace("guards", "other"), set()), (TOPIC, {"cooking"}), (TOPIC.replace("cooking", "none"), set())):
        with pytest.raises(SystemExit):
            topics.parse(text, taken)


def run(code: str, tmp_path: Path, config: str) -> str:
    """Run code in a fresh process with its own mosv.toml and topics.toml (both are read at import)."""
    (tmp_path / "mosv.toml").write_text(config, encoding="utf-8")
    (tmp_path / "topics.toml").write_text(TOPIC, encoding="utf-8")
    env = {**os.environ, "MOSV_CONFIG": str(tmp_path / "mosv.toml"), "MOSV_TOPICS": str(tmp_path / "topics.toml"), "MOSV_MODEL": "mine"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env=env)
    return out.stdout + out.stderr[-500:]


MINE = '[models.mine]\nfamily = "qwen3"\nhf = "m/hf"\nbase_gguf = "m/b.gguf"\ngguf_dir = "m/out"\nlayers = [1, 2, 3]\nstop = "<|im_end|>"\n'


def test_an_own_model_and_topic_come_from_the_files(tmp_path):
    out = run("from mosv.model import TARGET, make_steer; from mosv.behaviors import guide, has_rules; "
              "s = make_steer(['none', 'cooking'], 16, 'cpu', ff=4); "
              "print(TARGET.name, TARGET.runs.name, s.layers, sorted(s.to_moe()['layers']), has_rules('cooking'), 'amounts' in guide('cooking'))", tmp_path, MINE)
    assert out.split() == "mine mine (1, 2, 3) [1, 2, 3] True True".split(), out


def test_an_incomplete_own_model_is_refused(tmp_path):
    assert "layers" in run("import mosv.model", tmp_path, MINE.replace("layers = [1, 2, 3]\n", ""))


def test_prompts_must_have_a_known_topic(tmp_path):
    path = tmp_path / "p.jsonl"
    for line, why in (('{"prompt": "x"}', "needs a topic"), ('{"topic": "cooking2", "prompt": "x"}', "no rules"), ("", "no prompts")):
        path.write_text(line, encoding="utf-8")
        with pytest.raises(SystemExit, match=why):
            make_answers.load(path)
    path.write_text('{"topic": "debugging", "prompt": "x"}', encoding="utf-8")
    assert make_answers.load(path)[0]["id"]


def test_only_answers_with_all_guards_and_three_quarters_of_the_checks_are_good():
    assert make_answers.good({"b1": True, "b2": True, "b3": True, "b4": False, "g1": True})
    assert not make_answers.good({"b1": True, "b2": True, "b3": True, "b4": True, "g1": False})
    assert not make_answers.good({"b1": True, "b2": True, "b3": False, "b4": False, "g1": True})


def test_the_report_counts_better_worse_and_cut_off():
    rows = [{"id": i, "topic": "debugging"} for i in "ab"]
    text = {k: {i: {"tokens": n, "finish": f, "answer": ""} for i in "ab"} for k, n, f in (("base", 200, "length"), ("mosv", 100, "stop"))}
    yes, no = ({**{f"b{i}": v for i in range(1, 5)}, "g1": True} for v in (True, False))
    got = compare.numbers(rows, text, {"base": {"a": no, "b": yes}, "mosv": {"a": yes, "b": yes}})["debugging"]
    assert (got["better"], got["worse"], got["same"], got["cut_off_base"], got["tokens_mosv"], got["behavior_mosv"]) == (1, 0, 1, 2, 100, 1.0)


def test_everyday_rows_need_no_label(tmp_path):
    path = tmp_path / "none.jsonl"
    path.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    assert everyday_texts(path, topics=["cooking"])[0]["label"] == "none"


def test_the_best_checkpoint_comes_from_the_log(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "RUNS", tmp_path)
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "log.jsonl").write_text('{"event": "done", "best_step": 50}\n', encoding="utf-8")
    assert build.best_checkpoint("r").name == "steer_0050.pt"
    with pytest.raises(SystemExit):
        build.best_checkpoint("missing")


def test_the_result_file_totals_a_report_and_holds_no_text(tmp_path):
    import json

    from mosv import summary

    report = tmp_path / "report"
    report.with_suffix(".json").write_text(json.dumps({
        "a": {"prompts": 4, "better": 3, "worse": 0, "same": 1, "cut_off_base": 2, "cut_off_mosv": 0, "guard_base": 0.5, "guard_mosv": 0.75},
        "b": {"prompts": 2, "better": 1, "worse": 1, "same": 0, "cut_off_base": 0, "cut_off_mosv": 0, "guard_base": 1.0, "guard_mosv": 1.0}}), encoding="utf-8")
    got = summary.test(report)
    assert got["total"] == {"prompts": 6, "better": 4, "worse": 1, "same": 1, "cut_off_base": 2, "cut_off_mosv": 0,
                            "guard_passed_base": 4, "guard_passed_mosv": 5}
    assert "prompt" not in json.dumps(got["topics"]).replace("prompts", "")


def test_the_report_leaves_a_looped_answer_out_of_the_token_mean():
    """A loop-stopped answer is stored with no token count; counted as 0 it pulled a topic's mean down (1025 for 1049)."""
    from mosv import compare

    rows = [{"id": "a", "topic": "t"}, {"id": "b", "topic": "t"}]
    text = {"base": {"a": {"tokens": 100, "finish": "stop"}, "b": {"tokens": 0, "finish": "loop"}},
            "mosv": {"a": {"tokens": 50, "finish": "stop"}, "b": {"tokens": 70, "finish": "stop"}}}
    got = compare.numbers(rows, text, None)["t"]
    assert (got["tokens_base"], got["cut_off_base"], got["tokens_mosv"]) == (100, 1, 60)


def test_the_gate_passes_only_when_habits_rise_and_the_guard_holds():
    from mosv import gate

    plain = [{"b1": False, "b2": False, "g1": True}] * 10
    better = [{"b1": True, "b2": False, "g1": True}] * 10
    unsound = [{"b1": True, "b2": True, "g1": True}] * 8 + [{"b1": True, "b2": True, "g1": False}] * 2
    assert gate.verdict(plain, better)["passes"] is True
    assert gate.verdict(plain, unsound) == {"prompts": 10, "behavior_plain": 0.0, "guard_plain": 1.0, "behavior_told": 1.0, "guard_told": 0.8, "passes": False}
    assert gate.verdict(plain, plain)["passes"] is False  # nothing learned


def test_the_gate_passes_a_habit_gain_of_exactly_its_limit():
    """0.5875 -> 0.6875 is a gain of 0.10, but 0.688 - 0.588 is 0.0999...: the gate failed Gemma's email on that (2026-12-02)."""
    from mosv import gate

    plain = [{"b1": True, "b2": True, "b3": False, "b4": False, "g1": True}] * 26 + [{"b1": True, "b2": True, "b3": True, "b4": False, "g1": True}] * 14
    told = [dict(r) for r in plain]
    for r in told[:16]:
        r["b3"] = True
    got = gate.verdict(plain, told)
    assert (got["behavior_plain"], got["behavior_told"]) == (0.588, 0.688) and got["passes"] is True


def test_the_gate_fails_a_topic_when_one_kind_of_prompt_loses_the_guard():
    """Gemma's email rules helped real-user requests and hurt template ones; mixed, the guard looked unchanged (2026-12-02)."""
    from mosv import gate

    rows = [{"id": f"u{i}", "topic": "email", "group": "real-user"} for i in range(20)] + [{"id": f"t{i}", "topic": "email", "group": "template"} for i in range(20)]
    ok, bad = {"b1": True, "g1": True}, {"b1": True, "g1": False}
    passed = {}
    for i in range(20):
        passed[f"u{i}:plain"] = {"b1": False, "g1": i < 12}   # real-user: guard 12 -> 16
        passed[f"u{i}:told"] = ok if i < 16 else bad
        passed[f"t{i}:plain"] = {"b1": False, "g1": True}     # template: guard 20 -> 16
        passed[f"t{i}:told"] = ok if i < 16 else bad
    got = gate.topic_verdict(rows, passed)
    assert (got["guard_plain"], got["guard_told"]) == (0.8, 0.8)                       # the average hides it
    assert got["groups"]["template"]["loses_guard"] and not got["groups"]["real-user"]["loses_guard"]
    assert got["passes"] is False
    assert gate.topic_verdict([{k: v for k, v in r.items() if k != "group"} for r in rows], passed)["passes"] is True


def test_the_report_flags_a_topic_whose_guard_fell():
    from mosv import compare

    rows = [{"id": str(i), "topic": "story"} for i in range(20)]
    text = {k: {str(i): {"tokens": 10, "finish": "stop"} for i in range(20)} for k in ("base", "mosv")}
    base = {str(i): {"b1": False, "b2": False, "b3": False, "b4": False, "g1": True} for i in range(20)}
    worse = {str(i): {"b1": True, "b2": True, "b3": True, "b4": True, "g1": i >= 3} for i in range(20)}
    one = {str(i): {"b1": True, "b2": True, "b3": True, "b4": True, "g1": i >= 1} for i in range(20)}
    assert compare.numbers(rows, text, {"base": base, "mosv": worse})["story"]["guard_fell"] is True
    assert compare.numbers(rows, text, {"base": base, "mosv": one})["story"]["guard_fell"] is False   # one flipped verdict is noise


def test_slot_ports_interleaves_cards_and_keeps_slot_counts():
    from mosv.answers import slot_ports

    use = [("Vulkan0", 8101, 2), ("Vulkan1", 8102, 4)]
    got = slot_ports(use)
    assert got[:4] == [8101, 8102, 8101, 8102]
    assert got.count(8101) == 2 and got.count(8102) == 4


def test_load_without_need_rules_accepts_custom_or_none_topics(tmp_path):
    path = tmp_path / "custom.jsonl"
    path.write_text('{"topic": "character", "prompt": "Write a character sheet."}\n{"topic": "none", "prompt": "2 + 2?"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="has no rules"):
        make_answers.load(path)
    loaded = make_answers.load(path, need_rules=False)
    assert [r["topic"] for r in loaded] == ["character", "none"]
