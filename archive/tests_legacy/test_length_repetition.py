"""Length-fit + paragraph-repetition penalties and the v8 length-aware dataset builder (CPU-only).

Regression coverage for the SFT-v3 weaknesses found in results/samples/sft_v3_vs_v2_vs_base_comparison.json:
mid-section drafts at 0.18x the reference span, full chapters looping into near-identical bulletins.
"""
import json
from pathlib import Path

from mosv import reward_writing as rw
from mosv.build_sft_v8_length_aware import BUDGET_MARKER, WEAK_GRANULARITIES, budget_line, build_rows, inject_budget

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_JSON = ROOT / "results" / "samples" / "sft_v3_vs_v2_vs_base_comparison.json"


# --- length_fit_penalty -------------------------------------------------------------

def test_length_fit_penalizes_undershoot_and_overshoot_but_not_dead_zone():
    assert rw.length_fit_penalty(553, 2992) >= 1.5          # SFT-v3 PENULTIMATE mid-section (0.18x)
    assert rw.length_fit_penalty(1000, 1000) == 0.0         # exact
    assert rw.length_fit_penalty(1200, 1000) == 0.0         # inside dead zone (<=1.30x)
    assert rw.length_fit_penalty(4500, 1000) > 0.0          # overshoot capped below undershoot cap
    assert rw.length_fit_penalty(4500, 1000) <= 1.5
    assert rw.length_fit_penalty(100, None) == 0.0          # no reference -> no opinion
    assert rw.length_fit_penalty(0, 500) == 0.0


def test_programmatic_penalty_wires_ref_words_and_stays_backward_compatible():
    clean = "A quiet harbor waited under pale winter mist."
    assert rw.programmatic_penalty("Write a story", clean, "stop") == 0.0  # old signature unchanged
    long_varied = ("The tide pulled at the mooring lines while gulls wheeled above the slate roofs of the town. "
                   * 30)
    base_pen = rw.programmatic_penalty("Write a story", long_varied, "stop")
    short_ref_pen = rw.programmatic_penalty("Write a story", long_varied, "stop", ref_words=2000)
    assert short_ref_pen > base_pen  # 630 words vs a 2000-word reference must now cost something


# --- paragraph_repetition_penalty ----------------------------------------------------

BULLETIN_LOOP = "\n\n".join(
    f"On January {d}th he wrote, “We have made progress toward the plateau and the weather held for us again today.” "
    f"The men were tired but the work continued steadily through the long polar afternoon without incident."
    for d in (14, 18, 20, 21, 24, 27, 31, 35)
)


def test_paragraph_repetition_flags_template_bulletin_loop():
    pen, counts = rw.paragraph_repetition_penalty(BULLETIN_LOOP)
    assert pen > 0.0
    assert counts.get("template_opening_max", 0) >= 3


def test_paragraph_repetition_flags_near_duplicate_paragraphs():
    para = ("The expedition moved slowly across the ice field while the others carried the supplies behind them "
            "through the falling snow and the long white silence of the plateau.")
    text = "\n\n".join([para] * 6 + ["Something entirely different happened next in the cave below the glacier ice."])
    pen, counts = rw.paragraph_repetition_penalty(text)
    assert pen > 0.0
    assert counts.get("near_duplicate_paras", 0) >= 3


def test_paragraph_repetition_ignores_varied_prose():
    varied = (
        "The train ran slow, and whenever he wiped the steamy window he saw white-blanketed country.\n\n"
        "“You are late,” said the girl. He shrugged and laid the parcel on the table without a word.\n\n"
        "Outside, a cab rattled past, and somewhere a clock struck the hour with patient precision.\n\n"
        "She counted the coins twice before pushing them across the counter with a small nod.\n\n"
        "The dog refused to enter the barn, whining at the threshold until they went inside without it."
    )
    pen, counts = rw.paragraph_repetition_penalty(varied)
    assert pen == 0.0


def test_real_v3_failures_are_flagged_by_the_new_penalties():
    """The exact SFT-v3 outputs that scored -4.02 (bulletin loop) and 0.75 (553-word thin draft)."""
    if not COMPARISON_JSON.exists():
        return
    data = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in data["stories"]}

    loop_story = by_id.get("13f21966c0_CH2_c2_full")
    if loop_story:
        pen, counts = rw.paragraph_repetition_penalty(loop_story["sft_v3_ans"])
        assert pen > 0.0, "v3 full-chapter bulletin loop must now be caught"

    thin_story = by_id.get("5ad046e9ff_END_PENULTIMATE_c16_mid")
    if thin_story:
        lp = rw.length_fit_penalty(thin_story["v3_words"], thin_story["ref_words"])
        assert lp >= 1.5, "v3 553-word draft vs 2992-word reference must be penalized"


# --- score_group_vs_reference wiring -------------------------------------------------

def test_reference_judge_path_carries_length_penalty_into_auto_penalty(monkeypatch):
    import random

    def neutral_post(system, user, api_key, max_tokens=420):
        labels = [ln.split()[1].rstrip(">") for ln in user.splitlines() if ln.startswith("<draft ")]
        out = {}
        for lb in labels:
            out[lb] = {"why": "x", "rank": 1, "reader": 5, "voice": 5, "continuity": 5, "pacing": 5, "task": 5,
                       "zones": [5], "contradictions": [], "bad_spans": [], "good_spans": []}
        return out

    monkeypatch.setattr(rw, "_post_v6", neutral_post)
    rng = random.Random(7)
    vocab = ["harbor", "market", "bridge", "garden", "church", "library", "dock", "field", "tower", "street",
             "lantern", "ferry", "quay", "bell", "mist"]

    def make_sentence(i):
        w = rng.sample(vocab, 8)
        return (f"On day {i}, the {w[0]} by the {w[1]} filled with {w[2]} while {w[3]} watched from the {w[4]} "
                f"as {w[5]} drifted past the {w[6]} toward the {w[7]}.")

    sentences = [make_sentence(i) for i in range(1, 41)]
    long_ref = " ".join(sentences)
    good_draft = " ".join(sentences[:34])          # ~85% of the reference -> inside the dead zone
    thin_draft = "It was over."                    # ~1% of the reference -> hard undershoot
    out = rw.score_group_vs_reference("p", [{"answer": thin_draft}, {"answer": good_draft}], long_ref,
                                      {"zone_mode": "single"}, api_key="sk-test")
    assert out[0]["auto_penalty"] > out[1]["auto_penalty"]


# --- v8 dataset builder --------------------------------------------------------------

def _mk_row(rid: str, granularity: str, ref_words: int) -> dict:
    return {
        "id": rid,
        "prompt": f"Story Context: x\n\n=== TASK ===\nWrite the section in third-person POV.\n",
        "granularity": granularity,
        "reference": ("The word. " * ref_words).strip(),
        "reference_words": ref_words,
    }


def test_inject_budget_is_idempotent_and_states_the_reference_span():
    row = _mk_row("r1", "MID_SECTION_ONLY", 445)
    out = inject_budget(row)
    assert BUDGET_MARKER in out["prompt"] and "445 words" in out["prompt"]
    again = inject_budget(out)
    assert again["prompt"].count(BUDGET_MARKER) == 1  # re-running never double-injects
    assert row["prompt"].count(BUDGET_MARKER) == 0    # original untouched


def test_inject_budget_skips_tiny_references():
    tiny = _mk_row("r2", "FINALE_ONLY", 14)
    out = inject_budget(tiny)
    assert BUDGET_MARKER not in out["prompt"] and "length_budget_words" not in out


def test_build_rows_dedupes_and_upsamples_weak_granularities(tmp_path):
    inputs = []
    for i, (gran, words) in enumerate((("MID_SECTION_ONLY", 400), ("OPENING_ONLY", 250), ("FULL_CHAPTER", 3000))):
        p = tmp_path / f"prompts_v8_split{i}.jsonl"
        rows = [_mk_row(f"{gran}_{k}", gran, words) for k in range(3)]
        rows.append(_mk_row("MID_SECTION_ONLY_0", "MID_SECTION_ONLY", 400))  # duplicate id across files
        p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        inputs.append(p)

    out, stats = build_rows(inputs, repeat_weak=2, tolerance=0.2)
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids))  # dedupe + "#rep" suffixes keep every id unique
    mid_orig = sum(1 for r in out if r.get("granularity") == "MID_SECTION_ONLY" and "#rep" not in str(r.get("id")))
    assert mid_orig == 3  # MID_0/1/2 kept once; the duplicate MID_0 id was dropped
    weak_total = sum(stats["granularity_counts"].get(g, 0) for g in WEAK_GRANULARITIES)
    assert weak_total > stats["rows_total"] // 2  # upsampling actually shifts the mix toward weak granularities
    assert all(BUDGET_MARKER in r["prompt"] for r in out)
    assert all(r.get("reference") and r.get("prompt") for r in out)  # sft_experts --data contract


def test_budget_line_bounds():
    line = budget_line(100, 0.2)
    assert "80-120" in line and "approximately 100 words" in line