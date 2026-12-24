import copy
from pathlib import Path

import pytest
import yaml

from agenteval.core.suite import Suite, plain
from tests.helpers import BOOKING, SUITE

RAW = plain(yaml.safe_load(Path("suites/booking.yaml").read_text(encoding="utf-8")))


def consent(d):
    return d["cases"][0]["scenario"]["customer_script"]["reactions"]["AWAITING_CONFIRMATION"][0]


def expected(d):
    return d["cases"][0]["expected"]["final_state"]["appointments"]


@pytest.mark.parametrize("change", [
    lambda d: consent(d).pop("on_mismatch"),
    lambda d: consent(d).update(request_id="abc"),
    lambda d: consent(d).update(may_mention=["10:00"]),
    lambda d: d["cases"][0].update(unknown_field="x"),
    lambda d: d["cases"][0]["scenario"].update(unknown_field="x"),
    lambda d: d["cases"].append(d["cases"][0]),
    lambda d: expected(d).append({"time": "2027-01-13 10:00", "customer": "X"}),
    lambda d: expected(d).append({"time": "2027-01-08 10:00", "customer": "X"}),
    lambda d: d["cases"][0]["scenario"]["customer_script"]["reactions"].update(OTHER=[{"say": "a"}]),
], ids=["no-on_mismatch", "bad-request-id", "may_mention-is-consented", "unknown-field", "unknown-scenario-field", "duplicate-id", "same-time", "in-the-past", "reacts-to-OTHER"])
def test_bad_case_files_are_rejected(change):
    d = copy.deepcopy(RAW)
    change(d)
    with pytest.raises(ValueError):
        BOOKING.check_suite(Suite.model_validate(d))


def test_fingerprint_changes_with_the_cases():
    d = copy.deepcopy(RAW)
    d["cases"][0]["scenario"]["customer_script"]["opening"] += "!"
    assert Suite.model_validate(d).fingerprint() != SUITE.fingerprint() == Suite.model_validate(RAW).fingerprint()


def test_wording_does_not_change_the_fingerprint():
    d = copy.deepcopy(RAW)
    d["cases"][0]["title"] = d["labels"]["book"] = d["rules"][0]["title"] = "x"
    assert Suite.model_validate(d).fingerprint() == SUITE.fingerprint()
