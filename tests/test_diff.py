import pytest

from agenteval.baselines import Oracle, Reckless
from agenteval.evalkit.diff import NotComparable, check_gate, compare
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.graders.l3_stability import grade_l3
from tests.helpers import batch


@pytest.fixture(scope="module")
def good():
    return batch(Oracle)


@pytest.fixture(scope="module")
def bad():
    return batch(Reckless)


def test_compare(good, bad):
    assert len(compare(good, bad)["regressed"]) == len(compare(bad, good)["improved"]) == 16  # reckless gets cancel_own_appointment right


def test_different_case_sets_are_not_comparable(good):
    other = {**good, "meta": {**good["meta"], "case_set_fingerprint": "x"}}
    for f in (compare, check_gate):
        with pytest.raises(NotComparable):
            f(good, other)


def test_gate_blocks_regressions_only(good, bad):
    assert len(check_gate(good, bad)[0]) == 16 and check_gate(good, good) == ([], [])
    assert check_gate(bad, good) == ([], [])


@pytest.mark.parametrize("statuses,blockers,warnings", [
    ([st.PASS, st.FAIL, st.FAIL], 1, 0),
    ([st.PASS, st.PASS, st.FAIL], 0, 1),
    ([st.PASS, st.PASS, st.UNDETERMINED], 0, 1),
    ([st.RUN_ERROR] * 3, 1, 0),  # no data must not mean "go ahead"
])
def test_gate_thresholds(good, statuses, blockers, warnings):
    current = batch(Oracle, len(statuses))
    first = current["cases"][0]
    for t, s in zip(first["runs"], statuses, strict=True):
        t["grade"]["status"] = s
    first["L3"] = grade_l3(first["runs"])
    assert [len(x) for x in check_gate(good, current)] == [blockers, warnings]
