import pytest

import agenteval.evalkit.graders as graders
from agenteval.baselines.sanity import check_matrix
from tests.helpers import CASE_SET


def test_baselines_match_every_cell():
    _, actual, mismatches = check_matrix(CASE_SET)
    assert len(actual) == 17 and mismatches == []


@pytest.mark.parametrize("layer", ["grade_l1a", "grade_l1b", "grade_l2"])
@pytest.mark.parametrize("verdict", [True, False])
def test_a_broken_grader_is_noticed(monkeypatch, layer, verdict):
    monkeypatch.setattr(graders, layer, lambda *a: {"passed": verdict, "reasons": [], "wrongdoing": not verdict})
    assert check_matrix(CASE_SET)[2]
