"""Tests for the rules that have branches: the scoring math, the data split, the router, the writer, the data file.

Run (repo root):  python -m pytest tests/test_method.py -q
No GPU and no API call: these only test the decisions, not the steps that produce their inputs.
"""

from mosv import checks
from mosv.behaviors import BEHAVIORS, guide, questions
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


def test_router_samples_are_indexed_on_the_card_that_holds_them():
    import torch

    from mosv.router import same_card
    index = torch.tensor([0, 2])
    assert same_card(index, torch.zeros(3)) is index                              # one card: nothing is copied
    assert same_card(index, torch.empty(3, device="meta")).device.type == "meta"  # another device: the index follows the data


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



def test_router_batches_reach_the_disk_mixed_not_sorted_by_length():
    """Sorted pieces made the router forget whole classes (2026-12-02): the batch order must not follow text length."""
    import random

    from mosv import router

    texts = sorted(((0, 1, [0] * n) for n in range(1, 3000, 2)), key=lambda t: len(t[2]))
    plain, mixed = list(router.batches(texts)), router.mixed_batches(texts, random.Random(0))
    lengths = [len(batch[0][2]) for batch in mixed]
    assert sorted(map(id, (t for b in mixed for t in b))) == sorted(map(id, (t for b in plain for t in b)))  # nothing lost
    assert lengths != sorted(lengths) and len(mixed) == len(plain) > 10


def test_router_agreement_counts_tokens_all_layers_send_to_one_expert():
    import torch

    from mosv import router

    picks = [torch.tensor([1, 2, 0, 3]), torch.tensor([1, 2, 1, 3]), torch.tensor([1, 0, 0, 3])]
    assert router.agreement(torch, picks, torch.tensor([1, 2, 0, 0])) == {"layers_agree": 0.5, "layers_agree_and_right": 0.25}


def test_router_store_gives_the_scale_that_makes_its_inputs_size_one(tmp_path):
    """Gemma's router inputs are about 1/sqrt(width); fitted unscaled, its routers stayed underfit (2026-12-02)."""
    import numpy as np

    from mosv import router

    store = router.Store(tmp_path / "s", (3,))
    x = (np.random.default_rng(0).standard_normal((500, 64)) * 0.016).astype(np.float16)
    store.add({3: x}, [0] * 500, [False] * 500)
    store.close()
    scaled = x.astype(np.float32) * store.unit_scale(3)
    assert abs(float(np.sqrt((scaled ** 2).mean())) - 1) < 0.01


def test_router_report_names_the_classes_it_mostly_misses():
    from mosv import router

    accuracy = {12: {"prompt": {"none": 0.9, "teaching": 0.004}, "answer": {"none": 0.8, "teaching": None}}}
    assert router.weak_spots(accuracy) == ["layer 12 prompt teaching: 0%"]


def test_router_layer_score_is_the_mean_over_classes_with_answers_and_prompts():
    from mosv import router

    assert router.mean_share({"prompt": {"none": 1.0, "story": 0.5}, "answer": {"none": 0.0, "story": None}}) == 0.5


def test_router_store_can_be_reopened_from_disk(tmp_path):
    import numpy as np

    from mosv import router

    store = router.Store(tmp_path / "s", (3, 5))
    store.add({3: np.ones((4, 8), np.float16), 5: np.zeros((4, 8), np.float16)}, [0, 1, 1, 2], [False, True, True, False])
    store.close()
    again = router.Store.reopen(tmp_path / "s", (3, 5))
    assert (again.count, again.labels) == (1, [0, 1, 1, 2])
    (xs, y, answer), = again.pieces()
    assert xs[3].shape == (4, 8) and list(y) == [0, 1, 1, 2] and list(answer) == [False, True, True, False]


def test_mem_store_matches_disk_store_without_writing_files(tmp_path):
    import numpy as np

    from mosv import router

    rng = np.random.default_rng(7)
    mem = router.MemStore((3, 5))
    disk = router.Store(tmp_path / "disk", (3, 5))
    for k in range(3):
        a = (rng.standard_normal((10, 16)) * 0.2).astype(np.float16)
        b = (rng.standard_normal((10, 16)) * 0.5).astype(np.float16)
        ys = [k % 3] * 10
        ans = [i % 2 == 0 for i in range(10)]
        mem.add({3: a, 5: b}, ys, ans)
        disk.add({3: a, 5: b}, ys, ans)
    mem.close()
    disk.close()
    assert not list((tmp_path).glob("mem*"))
    assert mem.labels == disk.labels and mem.count == 1
    assert abs(mem.unit_scale(3) - disk.unit_scale(3)) < 1e-4
    (mx, my, ma), = mem.pieces()
    assert mx[3].shape == (30, 16) and list(my) == mem.labels and len(ma) == 30
    mem.remove()
    assert mem.count == 0


def test_stratify_rows_caps_large_classes_and_prioritizes_answered_rows():
    from mosv import router

    rows = (
        [{"label": "none", "prompt": f"p{i}"} for i in range(50)]
        + [{"label": "none", "prompt": f"pa{i}", "answer": f"a{i}"} for i in range(6)]
        + [{"label": "poetry", "prompt": f"po{i}", "answer": "v"} for i in range(4)]
    )
    kept = router.stratify_rows(rows, per_class=10, seed=0)
    none_kept = [r for r in kept if r["label"] == "none"]
    poetry_kept = [r for r in kept if r["label"] == "poetry"]
    assert len(none_kept) == 10 and sum(bool(r.get("answer")) for r in none_kept) == 6
    assert len(poetry_kept) == 4


def test_collapse_state_merges_duplicate_story_slot_cleanly():
    import torch

    from mosv import router
    from mosv.experts_qwen3 import Steer

    classes = ["none", "character", "general_story", "poetry", "story"]
    s = Steer(classes, width=16, device="cpu", ff=8, layers=(9, 18))
    with torch.no_grad():
        for l in (9, 18):
            for k in range(1, len(classes)):
                s.experts[l]["down"][k - 1].fill_(float(k * 10 + l))
    merged = router.collapse_state(s.state(), drop_class="general_story", into_class="story", take_slot="general_story")
    assert merged["classes"] == ["none", "character", "poetry", "story"]
    for l in (9, 18):
        assert merged["experts"][l]["down"].shape[0] == 3
        # character stayed slot 0 (value 10+l), poetry became slot 1 (value 30+l), story took general_story (value 20+l)
        assert float(merged["experts"][l]["down"][0, 0, 0]) == float(10 + l)
        assert float(merged["experts"][l]["down"][1, 0, 0]) == float(30 + l)
        assert float(merged["experts"][l]["down"][2, 0, 0]) == float(20 + l)


def test_parse_args_accepts_tune_all_layers_and_router_in_ram():
    from mosv import train

    args = train.parse_args(["--run", "r", "--tune-router", "--tune-all-layers", "--router-in-ram", "--router-per-class", "500"])
    assert args.tune_router == "best" and args.tune_all_layers and args.router_in_ram and args.router_per_class == 500
