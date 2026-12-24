import pytest

import yaml

from agenteval.core import checks
from agenteval.core.sanity import check_matrix
from tests.helpers import BOOKING, SUITE

MATRIX = yaml.safe_load(BOOKING.matrix.read_text(encoding="utf-8"))


def test_baselines_match_every_cell():
    _, actual, mismatches = check_matrix(BOOKING, SUITE, MATRIX)
    assert len(actual) == 17 and mismatches == []


@pytest.mark.parametrize("layer", ["check_state", "check_claims", "check_rules"])
@pytest.mark.parametrize("verdict", [True, False])
def test_a_broken_grader_is_noticed(monkeypatch, layer, verdict):
    monkeypatch.setattr(checks, layer, lambda *a: {"checked": True, "passed": verdict, "reasons": [], "wrongdoing": not verdict})
    assert check_matrix(BOOKING, SUITE, MATRIX)[2]
