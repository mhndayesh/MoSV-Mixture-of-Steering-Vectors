"""Tests for the system-design branches: every branch is complete, and adding branches leaves released caches valid.

Run (ai-training-rocm-windows venv, repo root):  python -m pytest tests/test_branches.py -q      (no GPU, no API call)
"""

from mosv.behaviors import BEHAVIORS, fingerprint, guide, questions
from mosv.branches import BRANCHES



def test_every_branch_has_four_checks_one_guard_and_its_own_rules():
    for name, entry in BRANCHES.items():
        assert list(questions(f"sd_{name}")) == ["b1", "b2", "b3", "b4", "g1"], name
        assert entry["rules"] in guide(f"sd_{name}"), name


def test_a_branch_is_told_the_general_rules_first():
    for name in BRANCHES:
        assert guide(f"sd_{name}").startswith(guide("system_design")), name


def test_branches_leave_the_released_fingerprint_and_topics_alone():
    assert fingerprint() == "ff62c5ab"  # stamp of data_review/qwen4b/build: changes only when BEHAVIORS itself changes
    assert not [topic for topic in BEHAVIORS if topic.startswith("sd_")]
