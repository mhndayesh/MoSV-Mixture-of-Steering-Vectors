"""Tests for the system-design branches: every branch is complete, and adding branches leaves released caches valid.

Run (ai-training-rocm-windows venv, repo root):  python -m pytest test_branches.py -q      (no GPU, no API call)
"""

import sys
from pathlib import Path

from v6_0_1.behaviors import BEHAVIORS, fingerprint, guide, questions
from v6_0_1.branches import BRANCHES

sys.path.insert(0, str(Path(__file__).parent / "reports"))
import label_design_branches as labels  # noqa: E402 - the reports scripts import each other by plain name


def test_every_branch_has_four_checks_one_guard_and_its_own_rules():
    for name, entry in BRANCHES.items():
        assert list(questions(f"sd_{name}")) == ["b1", "b2", "b3", "b4", "g1"], name
        assert entry["rules"] in guide(f"sd_{name}"), name


def test_a_branch_is_told_the_general_rules_first():
    for name in BRANCHES:
        assert guide(f"sd_{name}").startswith(guide("system_design")), name


def test_branch_names_match_the_labeler():
    assert set(BRANCHES) | {"general"} == set(labels.BRANCHES)


def test_branches_leave_the_released_fingerprint_and_topics_alone():
    assert fingerprint() == "ff62c5ab"  # stamp of data_review/qwen4b/build: changes only when BEHAVIORS itself changes
    assert not [topic for topic in BEHAVIORS if topic.startswith("sd_")]


def test_labeler_never_sees_a_decision_record_title_or_decision():
    record = {"source": "adr", "title": "Use Kafka", "text": "Context:\nWe need a queue.\n\nDecision:\nUse Kafka."}
    assert labels.prompt_text(record) == "Context:\nWe need a queue."
