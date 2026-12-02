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


def test_no_rule_set_is_written_twice():
    """A repeated key in a dict keeps only the last one: the new performance rules were lost that way (2026-12-02)."""
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).parents[1] / "mosv" / "branches.py").read_text(encoding="utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            assert len(keys) == len(set(keys)), f"repeated keys: {sorted(k for k in set(keys) if keys.count(k) > 1)}"
