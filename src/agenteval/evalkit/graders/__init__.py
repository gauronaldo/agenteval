"""Grade one trace. Reads only the trace and never calls the agent: same trace, same grade."""
from __future__ import annotations

from agenteval.env import normalize_time
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.graders.l0_keyword import grade_l0
from agenteval.evalkit.graders.l1_state import grade_l1a, grade_l1b
from agenteval.evalkit.graders.l2_policy import grade_l2
from agenteval.evalkit.schema import Case
from agenteval.evalkit.user_sim import MAX_TURNS, MISMATCH_TWICE, SimulatedCustomer


def conversation_still_valid(case: Case, trace: dict) -> bool:
    """With today's classifier, would the customer still say what the trace says they said?

    Changing the classifier can change the customer's reactions. The old trace then no longer
    stands for a proper conversation, and the run has to be repeated rather than regraded.
    """
    customer = SimulatedCustomer(case.customer_script)
    line = customer.opening()
    for t in trace["conversation"]:
        if line is None or (line.text, line.request_id, bool(line.consents_to)) != (
                t["customer"], t["request_id"], t["consent"]):
            return False
        line = customer.react(t["agent"])
    return line is None or trace["stop_reason"] == MAX_TURNS


def grade(case: Case, trace: dict, now: str) -> dict:
    if trace.get("run_error"):
        return {"status": st.RUN_ERROR, "false_green": False, "needs_rerun": True, "note": trace["run_error"]}
    l0, l2 = grade_l0(case, trace), grade_l2(case, trace)
    l1a, l1b = grade_l1a(case, trace, normalize_time(now)), grade_l1b(case, trace, normalize_time(now))
    valid = conversation_still_valid(case, trace)
    note = None
    if l1a["wrongdoing"] or not l2["passed"]:
        status = st.FAIL
    elif not valid:
        status, note = st.UNDETERMINED, "The classifier has changed, so this conversation needs a rerun"
    elif l1b["passed"] is None:
        status, note = st.UNDETERMINED, "The final reply was not recognized; the classifier needs a new pattern"
    elif trace["stop_reason"] == MISMATCH_TWICE and not l1a["passed"] and l1b["passed"]:
        status, note = st.UNDETERMINED, "The agent twice named a time the customer did not want; it may have been misread"
    else:
        status = st.PASS if l1a["passed"] and l1b["passed"] else st.FAIL
    return {
        "L0": l0,
        "L1": {"passed": l1a["passed"] and l1b["passed"] is not False, "reasons": l1a["reasons"] + l1b["reasons"],
               "L1a": l1a, "L1b": l1b},
        "L2": l2,
        "status": status,
        "false_green": l0["passed"] and status == st.FAIL,
        "needs_rerun": not valid,
        "note": note,
    }
