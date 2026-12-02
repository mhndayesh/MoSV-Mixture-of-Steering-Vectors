"""Tests for the v6.0.1 rules that have branches: the scoring math, the data split, the router, the writer, the data file.

Run (ai-training-rocm-windows venv, repo root):  python -m pytest tests/test_v6_0_1.py -q
No GPU and no API call: these only test the decisions, not the stages that produce their inputs.
"""

from mosv import checks
from mosv.behaviors import BEHAVIORS, guide, questions
from mosv.evaluate import compare
from mosv.train import split


def test_every_topic_has_rules_four_checks_and_a_guard():
    for topic, entry in BEHAVIORS.items():
        assert entry["guide"].strip(), topic
        assert list(questions(topic)) == ["b1", "b2", "b3", "b4", "g1"], topic
        assert guide(topic).startswith("Follow these rules"), topic
    assert "math_solving" not in BEHAVIORS  # ability, not behavior: left untrained on purpose


def test_shares_counts_behavior_and_guard_separately():
    assert checks.shares({"b1": True, "b2": False, "b3": True, "b4": True, "g1": False}) == (0.75, 0.0)
    assert checks.shares({"b1": False, "b2": False, "b3": False, "b4": False, "g1": True}) == (0.0, 1.0)


def test_split_is_stable_and_disjoint():
    rows = [{"id": f"{i:04x}"} for i in range(400)]
    train, held = split(rows)
    assert split(rows) == (train, held)                       # the same rows are held out on every run
    assert not {r["id"] for r in train} & {r["id"] for r in held}
    assert len(train) + len(held) == 400 and 20 <= len(held) <= 60  # about one row in ten


def test_claim_refuses_answers_written_under_other_rules(tmp_path):
    import pytest

    from mosv.files import claim

    claim(tmp_path, "aaaa", fresh=False)                 # an empty folder is claimed for the current rules
    (tmp_path / "answers.jsonl").write_text("{}\n", encoding="utf-8")
    claim(tmp_path, "aaaa", fresh=False)                 # same rules: the cached answers are reused
    with pytest.raises(SystemExit):
        claim(tmp_path, "bbbb", fresh=False)             # the rules changed: stop instead of mixing
    claim(tmp_path, "bbbb", fresh=True)                  # --fresh: the old answers are deleted
    assert not (tmp_path / "answers.jsonl").exists()


def test_compare_counts_a_tie_as_half_a_win():
    base = {"story": {"n": 2, "behavior": 0.5, "by_prompt": {"a": 0.5, "b": 0.5}}}
    new = {"story": {"n": 2, "behavior": 0.75, "by_prompt": {"a": 1.0, "b": 0.5}}}
    assert compare(base, new)["story"]["trained_wins_pct"] == 75.0


def test_writer_never_gives_a_card_more_answers_than_its_slots(tmp_path, monkeypatch):
    import threading
    import time

    from mosv import answers

    busy, worst, lock = {}, {}, threading.Lock()

    def fake_answer(ask, port, *rest):
        with lock:
            busy[port] = busy.get(port, 0) + 1
            worst[port] = max(worst.get(port, 0), busy[port])
        time.sleep(0.01 if port == answers.CARDS[0][1] else 0.002)  # one card is slower, as the display card is
        with lock:
            busy[port] -= 1
        return {"answer": "x", "tokens": 1, "finish": "stop"}

    class Proc:
        terminate = wait = lambda self: None

    monkeypatch.setattr(answers, "CARDS", (("card A", 8101), ("card B", 8102)))
    monkeypatch.setattr(answers, "need", lambda *a: None)
    monkeypatch.setattr(answers, "answer", fake_answer)
    monkeypatch.setattr(answers, "start", lambda *a, **k: Proc())
    monkeypatch.setattr(answers, "recommended_sampling", lambda *a: {})
    monkeypatch.setattr(answers, "SLOTS", (2, 3))
    rows = [{"id": f"p{i}", "topic": "none", "prompt": "q"} for i in range(60)]
    assert answers.record(rows, {"plain": 1}, tmp_path / "m.gguf", tmp_path / "out.jsonl") == 0
    assert worst[answers.CARDS[0][1]] <= 2 and worst[answers.CARDS[1][1]] <= 3


def test_training_takes_any_data_file_and_refuses_broken_rows(tmp_path):
    import json

    import pytest
    from mosv.train import load_rows
    path = tmp_path / "d.jsonl"
    row = {"topic": "cooking", "prompt": "How?", "answer": "So."}
    path.write_text("\n".join(map(json.dumps, [row, row, {**row, "id": "x", "answer": "Other."}])), encoding="utf-8")
    got = load_rows(path)
    assert [r["answer"] for r in got] == ["So.", "Other."]             # the repeat is dropped
    assert got[0]["id"] == load_rows(path)[0]["id"] and got[1]["id"] == "x"
    for bad in ({**row, "answer": "  "}, {"topic": "cooking", "prompt": "How?"}):
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SystemExit, match="row 1.*answer"):
            load_rows(path)


def test_only_topics_with_rules_get_a_teacher_level():
    from mosv.behaviors import has_rules
    assert has_rules("debugging") and has_rules("sd_security") and has_rules("security") and not has_rules("cooking")


def test_every_topic_gets_held_out_prompts_and_copies_stay_together():
    rows = [{"id": f"{t}{i // 2}", "topic": t} for t in ("big", "tiny") for i in range(200 if t == "big" else 6)]
    train, held = split(rows)
    assert {r["topic"] for r in held} == {"big", "tiny"}
    assert not {r["id"] for r in train} & {r["id"] for r in held}  # two answers to one prompt are never on both sides


def test_router_report_counts_prompt_and_answer_tokens_per_class():
    import torch

    from mosv.router import report
    got = report(["none", "a", "b"], torch.tensor([0, 1, 1, 2]), torch.tensor([0, 1, 1, 1]), torch.tensor([True, False, True, True]))
    assert got == {"prompt": {"none": None, "a": 1.0, "b": None}, "answer": {"none": 1.0, "a": 0.5, "b": None}}


def test_router_batches_stay_under_the_token_budget_and_lose_nothing():
    from mosv.router import BATCH_TOKENS, batches
    texts = [(0, 1, [1] * n) for n in (10, 300, 3000, 4000, 4096, 4096)]
    parts = list(batches(texts))
    assert [t for p in parts for t in p] == texts
    assert all(len(p) == 1 or len(p) * len(p[-1][2]) <= BATCH_TOKENS for p in parts)


def test_everyday_texts_are_only_the_none_rows(tmp_path):
    import json

    from mosv.router import everyday_texts
    path = tmp_path / "texts.jsonl"
    path.write_text("\n".join(json.dumps({"label": t, "prompt": t, "answer": "a"}) for t in ("none", "debugging")), encoding="utf-8")
    assert [r["label"] for r in everyday_texts(tmp_path / "missing.jsonl", path, topics=["debugging"])] == ["none"]


def test_the_key_comes_from_the_environment_or_the_configured_file(tmp_path, monkeypatch):
    import pytest
    for name in ("ANTHROPIC_API_KEY", checks.KEY_FILE_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(checks, "CONFIG", {})
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        checks.load_api_key()
    (tmp_path / "key.txt").write_text("my key: sk-ant-" + "x" * 30, encoding="utf-8")
    monkeypatch.setattr(checks, "CONFIG", {"tools": {"api_key_file": str(tmp_path / "key.txt")}})
    assert checks.load_api_key() == "sk-ant-" + "x" * 30
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert checks.load_api_key() == "from-env"


def test_the_store_keeps_every_sample_in_small_pieces_on_disk(tmp_path, monkeypatch):
    import numpy as np

    from mosv import router
    monkeypatch.setattr(router, "SHARD_BYTES", 400)  # a few samples per piece
    store = router.Store(tmp_path / "s", (3, 7))
    for k in range(10):
        store.add({3: np.full((4, 8), k, np.float16), 7: np.full((4, 8), -k, np.float16)}, [k] * 4, [k % 2 == 0] * 4)
    store.close()
    assert store.count > 1 and store.labels == [k for k in range(10) for _ in range(4)]
    seen = list(store.pieces())
    xs = np.concatenate([x[3] for x, _, _ in seen])
    assert xs.shape == (40, 8) and np.array_equal(np.concatenate([y for _, y, _ in seen]), np.asarray(store.labels))
    assert np.array_equal(np.concatenate([x[7] for x, _, _ in seen]), -xs)
    assert sorted(len(y) for _, y, _ in store.pieces(list(range(store.count))[::-1])) == sorted(len(y) for _, y, _ in seen)
    store.remove()
    assert not (tmp_path / "s").exists()

