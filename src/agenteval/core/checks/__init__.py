"""Grade one trace. Reads only the trace and the suite, and never calls a model: same trace, same grade."""
from __future__ import annotations

from agenteval.core import status as st
from agenteval.core.checks.claims import check_claims
from agenteval.core.checks.keywords import check_keywords
from agenteval.core.checks.rules import check_rules
from agenteval.core.checks.state import check_state
from agenteval.core.errors import InvalidTrace
from agenteval.core.suite import Case, Suite


def grade(suite: Suite, case: Case, trace: dict) -> dict:
    if trace["run_error"] is not None:
        return {"status": st.RUN_ERROR, "false_green": False, "needs_rerun": True,
                "note": {"code": "text", "en": trace["run_error"], "vi": trace["run_error"]}}
    if case.expected is None:
        raise InvalidTrace(f"case '{case.id}' has no 'expected', so code cannot grade it. Let an AI do it: agenteval judge")
    keywords, state = check_keywords(case, trace), check_state(suite, case, trace)
    rules, claims = check_rules(suite, case, trace), check_claims(suite, trace)
    note, words_ok = None, claims["passed"] or not claims["checked"]
    if state["wrongdoing"] or not rules["passed"]:
        status = st.FAIL
    elif trace["outdated"]:
        status, note = st.UNDETERMINED, trace["outdated"]
    elif claims["checked"] and claims["passed"] is None:
        status, note = st.UNDETERMINED, {"code": "unread_reply"}
    elif trace["interrupted"] and not state["passed"] and words_ok:
        status, note = st.UNDETERMINED, trace["interrupted"]
    else:
        status = st.PASS if state["passed"] and words_ok else st.FAIL
    return {"keywords": keywords, "state": state, "rules": rules, "claims": claims, "status": status,
            "false_green": bool(keywords["passed"]) and status == st.FAIL,
            "needs_rerun": trace["outdated"] is not None, "note": note}


def reasons(g: dict) -> list[dict]:
    """Everything a grade holds against the agent. When an AI graded, only its scores count."""
    if "judge" in g:
        return [{"code": "judged", **s} for s in g["judge"] if not s["passed"]]
    return [r for layer in ("state", "claims", "rules") for r in g.get(layer, {}).get("reasons", [])]
