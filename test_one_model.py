"""The one-model writer must write exactly what the training model computes. Tiny random Qwen3 on the CPU: no GPU.

Run (ai-training-rocm-windows venv, repo root):  python -m pytest test_one_model.py -q
"""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from one_model.writer import Job, Writer, pick_token
from v5 import steer as steer_module

GREEDY = {"temperature": 0, "top_k": 0, "top_p": 1.0}
SAMPLED = {"temperature": 0.7, "top_k": 20, "top_p": 0.8}


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=199, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=8,
                      num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    return Qwen3ForCausalLM(cfg).float().eval()


def experts(model, monkeypatch, strength=0.5):
    monkeypatch.setattr(steer_module, "LAYERS", (1, 2))
    s = steer_module.Steer(["none", "a", "b"], 64, "cpu", ff=8)
    for l in (1, 2):
        s.gate[l].normal_()
        with torch.no_grad():
            s.experts[l]["down"].normal_(std=strength)
            s.experts[l]["gate"].normal_()
            s.experts[l]["up"].normal_()
    s.attach(model)  # the training hook: what the writer must agree with
    return s


def jobs(n=7):
    g = torch.Generator().manual_seed(1)
    return [Job(torch.randint(3, 199, (3 + 5 * i,), generator=g).tolist(), max_new=20 + i, seed=i) for i in range(n)]


def by_rereading(model, job):
    """The slow, certain way: the training model reads the whole text again for every new token."""
    ids = list(job.prompt)
    with torch.no_grad():
        for _ in range(job.max_new):
            ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[len(job.prompt):]


def test_greedy_answers_equal_rereading_the_text(model):
    for j in Writer(model, lanes=((3, 128),)).run(jobs(), GREEDY):
        assert j.out == by_rereading(model, j) and j.finish == "length"


def test_greedy_answers_with_experts_equal_the_training_hook(model, monkeypatch):
    plain = [j.out for j in Writer(model, lanes=((3, 128),)).run(jobs(), GREEDY)]
    s = experts(model, monkeypatch)
    written = Writer(model, s, lanes=((3, 128),)).run(jobs(), GREEDY)
    assert [j.out for j in written] != plain  # the experts really act
    for j in written:
        assert j.out == by_rereading(model, j)
    assert min(int(c[0]) for c in s.routed.values()) > 0 and min(int(c[1:].sum()) for c in s.routed.values()) > 0


def test_the_writer_sees_an_optimizer_step_at_once(model, monkeypatch):
    s = experts(model, monkeypatch, strength=0.0)
    w = Writer(model, s, lanes=((3, 128),))
    before = [j.out for j in w.run(jobs(), GREEDY)]
    opt = torch.optim.SGD(s.parameters(), lr=50.0)
    ids = torch.randint(3, 199, (2, 30))
    model(ids, labels=ids).loss.backward()
    opt.step()
    after = w.run(jobs(), GREEDY)
    assert [j.out for j in after] != before
    for j in after:
        assert j.out == by_rereading(model, j)


def test_an_answer_does_not_depend_on_slot_or_neighbours(model):
    alone = [Writer(model, lanes=((1, 128),)).run([j], SAMPLED)[0].out for j in jobs()]
    together = [j.out for j in Writer(model, lanes=((5, 128),)).run(jobs(), SAMPLED)]
    assert together == alone


def test_a_parked_answer_goes_on_as_if_it_had_stayed(model, monkeypatch):
    s = experts(model, monkeypatch)
    one_lane = [j.out for j in Writer(model, s, lanes=((4, 128),)).run(jobs(), SAMPLED)]
    parked = Writer(model, s, lanes=((4, 32), (2, 128))).run(jobs(), SAMPLED)  # most answers outgrow 32 tokens
    assert [j.out for j in parked] == one_lane and all(j.finish for j in parked)


def test_stop_tokens_full_slots_and_loops_end_an_answer(model):
    free = Writer(model, lanes=((2, 128),)).run(jobs(1), GREEDY)[0].out
    stopped = Writer(model, lanes=((2, 128),), stop=(free[5],)).run(jobs(1), GREEDY)[0]
    assert stopped.finish == "stop" and stopped.out == free[:free.index(free[5])]
    full = Writer(model, lanes=((2, 12),)).run([Job([5, 6, 7], max_new=50)], GREEDY)[0]
    assert full.finish == "length" and len(full.prompt) + len(full.out) == 12
    looped = Writer(model, lanes=((2, 128),)).run([Job([5, 6, 7], max_new=50)], GREEDY, is_loop=lambda t: len(t) > 10)[0]
    assert looped.finish == "loop"
    with pytest.raises(ValueError):
        Writer(model, lanes=((2, 12),)).run([Job(list(range(3, 15)), max_new=5)], GREEDY)


def test_sampling_matches_llama_cpp_order_by_hand():
    # scores whose plain shares are 0.5, 0.3, 0.15, 0.05: top-p 0.7 keeps the first two, THEN temperature sharpens them
    shares = torch.tensor([0.05, 0.5, 0.15, 0.3])
    u = torch.linspace(0.0005, 0.9995, 1000)
    got = pick_token(shares.log().repeat(1000, 1), u, temperature=0.5, top_k=4, top_p=0.7)
    assert set(got.tolist()) == {1, 3}
    assert abs((got == 1).float().mean().item() - 0.25 / (0.25 + 0.09)) < 0.005
    assert set(pick_token(shares.log().repeat(1000, 1), u, 1.0, 1, 1.0).tolist()) == {1}


def test_only_missing_answers_are_written():
    from one_model.train import wanted
    rows = [{"id": "a"}, {"id": "b"}]
    assert wanted(rows, {"plain": 1, "told": 2}, {("a", "plain", 0), ("a", "told", 1), ("b", "told", 0)}) == [
        (rows[0], "told", 0), (rows[1], "plain", 0), (rows[1], "told", 1)]


def test_keep_uses_the_released_keep_rule():
    from one_model.train import keep
    row = lambda i: {"id": i, "topic": "debugging", "prompt": "p"}  # noqa: E731
    answer = lambda i, v, c=0, finish="stop": {**row(i), "variant": v, "copy": c, "answer": f"{v}{c}", "tokens": 5, "finish": finish}  # noqa: E731
    verdict = lambda a, yes, guard=True: {"id": a["id"], "variant": a["variant"], "copy": a["copy"],  # noqa: E731
                                          "pass": {**{f"b{n}": n <= yes for n in range(1, 5)}, "g1": guard}}
    good, weak, cut = answer("a", "told", 0), answer("a", "told", 1), answer("b", "told", finish="length")
    plain = [answer("a", "plain"), answer("b", "plain")]
    verdicts = [verdict(plain[0], 1), verdict(plain[1], 0), verdict(good, 4), verdict(weak, 3), verdict(cut, 4)]
    kept, reasons = keep([row("a"), row("b"), row("c")], [*plain, good, weak, cut], verdicts)
    assert [(k["id"], k["answer"], k["base_behavior"]) for k in kept] == [("a", "told0", 0.25)]
    assert reasons == {"debugging": {"kept": 1, "cut off": 1, "not answered or not checked": 1}}
