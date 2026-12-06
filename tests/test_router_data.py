"""Tests for the router data pipeline (router_data/): no network, no GPU.

Run (repo root):  python -m pytest tests/test_router_data.py -q
"""

import json
import random

import pytest

from router_data import build, collect, eval_answers, fetch, files, groups, label, score, sources, write_answers

LONG = "word " * 60  # long enough for sources.fits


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
    base = {"finish": "stop", "answer": "x"}  # "system_design" is the topic of saved answers: not a class, so the prompt's label counts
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


def test_a_source_without_its_raw_files_is_skipped_with_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sources, "RAW", tmp_path)
    assert [list(reader()) for reader in sources.SOURCES] == [[]] * 5
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == ["skipped " + reader.__name__ for reader in sources.SOURCES]
    assert [sources.PRIVATE in line for line in lines] == [True, False, False, True, False]  # the others: run fetch first


def test_collect_reads_what_is_there_and_stops_when_nothing_is(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(collect, "ROWS", tmp_path / "rows.jsonl")
    monkeypatch.setattr(collect, "TOPIC_DATA", tmp_path / "topics")
    with pytest.raises(SystemExit, match="router_data.fetch"):
        collect.main([])
    question = {"site": "serverfault", "title": "A title", "body": f"<p>{LONG}</p>", "score": 3, "tags": ["failover"]}
    (tmp_path / "se_api").mkdir()
    (tmp_path / "se_api" / "questions.json").write_text(json.dumps([question, question, {**question, "body": "<p>short</p>"}]))
    collect.main([])
    rows = files.read(tmp_path / "rows.jsonl")
    assert [(r["source"], r["prompt"]) for r in rows] == [("serverfault", "A title\n\n" + LONG.strip())]


def test_fetch_asks_only_for_the_tags_the_file_lacks(tmp_path, monkeypatch):
    asked, path = [], tmp_path / "se_api" / "questions.json"
    monkeypatch.setattr(fetch, "TAGS", {"devops": ["deployment", "kubernetes"]})
    monkeypatch.setattr(fetch, "api_page", lambda site, tag: asked.append(tag) or [{"site": site, "tag": tag, "title": tag}])
    fetch.api_questions(path)
    monkeypatch.setattr(fetch, "TAGS", {"devops": ["deployment", "kubernetes", "monitoring"]})
    fetch.api_questions(path)
    assert asked == ["deployment", "kubernetes", "monitoring"]
    assert [q["tag"] for q in json.loads(path.read_text())] == asked


def test_sample_is_the_same_as_before_or_says_what_to_run():
    rows = list(range(50))
    assert files.sample(rows, 12, 5, "") == random.Random(5).sample(rows, 12)
    assert sorted(files.sample(rows[:3], 12, 5, "")) == [0, 1, 2]
    with pytest.raises(SystemExit, match="run collect first"):
        files.sample([], 12, 5, "run collect first")


def labeled(folder, monkeypatch) -> None:
    """Four collected questions in `folder`: two clear ones from good sources, one unclear, one from a how-to source."""
    rows = [{"id": str(i), "key": f"key {i}", "source": source, "prompt": f"question {i}"}
            for i, source in enumerate(["dba", "security", "dba", "serverfault"])]
    verdicts = [("performance", True), ("security", True), ("performance", False), ("security", True)]
    files.write(folder / "rows.jsonl", rows)
    files.write(folder / "labels.jsonl", [{"id": str(i), "group": g, "clear": c} for i, (g, c) in enumerate(verdicts)])
    for module in (score, build):
        monkeypatch.setattr(module, "ROWS", folder / "rows.jsonl")
        monkeypatch.setattr(module, "LABELS", folder / "labels.jsonl")


def test_answers_come_only_from_clear_labels_and_good_sources(tmp_path, monkeypatch):
    labeled(tmp_path, monkeypatch)
    assert [(r["id"], r["group"]) for r in score.clear_rows()] == [("0", "performance"), ("1", "security")]
    assert sorted(r["id"] for r in score.candidates(10)) == ["0", "1"]
    monkeypatch.setattr(write_answers, "is_held", lambda key: key == "key 1")
    monkeypatch.setattr(eval_answers, "is_held", lambda key: key == "key 1")
    assert [(r["id"], r["topic"]) for r in write_answers.pick(10)] == [("0", "performance")]
    with pytest.raises(SystemExit, match="no held-out performance question"):
        eval_answers.prompts(1)


def test_build_names_missing_inputs_and_needs_none_rows(tmp_path, monkeypatch, capsys):
    labeled(tmp_path, monkeypatch)
    for module in (build, collect):
        monkeypatch.setattr(module, "TOPIC_DATA", tmp_path / "topics")
    for name in ("EVERYDAY", "ANSWERS"):
        monkeypatch.setattr(build, name, tmp_path / "missing.jsonl")
    with pytest.raises(SystemExit, match="--extra FILE"):
        build.main(["--out", str(tmp_path / "out")])
    said = capsys.readouterr().out
    assert said.count("skipped") == 3 and "debugging" in said and "none" in said and "answers" in said
    assert not (tmp_path / "out").exists()
    files.write(tmp_path / "mine.jsonl", [{"label": "none", "prompt": f"everyday request {i}"} for i in range(40)])
    build.main(["--out", str(tmp_path / "out"), "--extra", str(tmp_path / "mine.jsonl")])
    made = files.read(tmp_path / "out" / "train.jsonl") + files.read(tmp_path / "out" / "held.jsonl")
    assert sorted({r["label"] for r in made}) == ["none", "performance", "security"] and len(made) == 44
    assert files.read(tmp_path / "out" / "held.jsonl")  # one prompt in ten is held out


def test_extra_rows_preserve_answers_for_none_controls(tmp_path, monkeypatch):
    labeled(tmp_path, monkeypatch)
    for module in (build, collect):
        monkeypatch.setattr(module, "TOPIC_DATA", tmp_path / "topics")
    for name in ("EVERYDAY", "ANSWERS"):
        monkeypatch.setattr(build, name, tmp_path / "missing.jsonl")
    files.write(tmp_path / "none_answered.jsonl", [{"label": "none", "prompt": f"math {i}", "answer": f"ans {i}"} for i in range(20)])
    build.main(["--out", str(tmp_path / "out2"), "--extra", str(tmp_path / "none_answered.jsonl")])
    made = files.read(tmp_path / "out2" / "train.jsonl") + files.read(tmp_path / "out2" / "held.jsonl")
    none_rows = [r for r in made if r["label"] == "none"]
    assert len(none_rows) == 20 and all(r["answer"].startswith("ans ") for r in none_rows)
