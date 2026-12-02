"""Tests for the router data pipeline (router_data/): no network, no GPU.

Run (ai-training-rocm-windows venv, repo root):  python -m pytest tests/test_router_data.py -q
"""

import pytest

from router_data import build, files, groups, label, sources


def test_the_locked_groups():
    assert groups.CLASSES == ["none", "debugging", "performance", "security"] and groups.GROUPS == ["performance", "security"]
    assert groups.fingerprint() == "af7550ca"  # the saved 24,152 labels were made under this prompt


def test_the_same_text_has_one_key_and_one_side():
    assert files.key("Hello,  World!") == files.key("hello world")
    assert files.key("Body text") in files.keys("A title\n\nBody text")
    held = [files.is_held(f"prompt {i}") for i in range(2000)]
    assert 150 < sum(held) < 250 and held == [files.is_held(f"prompt {i}") for i in range(2000)]


def test_only_long_enough_prose_is_used():
    assert not sources.fits("too short") and sources.fits("word " * 60) and not sources.fits("word " * 900)
    assert sources.prose("<p>" + "text " * 100 + "</p>") and not sources.prose("<pre>" + "code " * 100 + "</pre>")


def test_locked_prompts_and_repeats_are_dropped():
    rows = [{"key": k, "label": "security", "prompt": k} for k in ("a", "b", "a", "locked")]
    assert [r["key"] for r in build.without_repeats(rows, {"locked"})] == ["a", "b"]


def test_an_answer_takes_its_prompts_label(monkeypatch):
    prompts = [{"key": files.key("the body"), "label": "security", "prompt": "t\n\nthe body"}]
    base = {"finish": "stop", "answer": "x"}
    monkeypatch.setattr(build, "read", lambda path: [
        {**base, "topic": "system_design", "prompt": "t\n\nthe body"}, {**base, "topic": "system_design", "prompt": "unknown"},
        {**base, "topic": "story", "prompt": "s"}, {**base, "topic": "debugging", "prompt": "d", "finish": "length"}])
    assert [(r["label"], r["key"]) for r in build.answer_rows(prompts)] == [("security", files.key("the body")), ("none", "s")]


def test_labels_from_other_groups_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels.jsonl")
    monkeypatch.setattr(label, "STAMP", tmp_path / "labels.stamp")
    label.check_stamp()                                   # nothing labeled yet: stamps the current groups
    (tmp_path / "labels.jsonl").write_text("{}\n")
    label.check_stamp()
    (tmp_path / "labels.stamp").write_text("other")
    with pytest.raises(SystemExit):
        label.check_stamp()
