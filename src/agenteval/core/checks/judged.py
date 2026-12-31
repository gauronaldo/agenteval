"""Grade one trace by the scores an AI gave it. Calls no model: the scores were saved in the trace.

Where the case has an expected result, code grades it too. That grade decides nothing here; it shows how far the AI can
be trusted.
"""
from __future__ import annotations

from agenteval.core import status as st
from agenteval.core.checks import grade
from agenteval.core.checks.keywords import check_keywords
from agenteval.core.judge import metrics
from agenteval.core.suite import Case, Suite

NOT_JUDGED = {"code": "text", "en": "The AI has not judged this run", "vi": "AI chưa chấm lần chạy này"}


def grade_by_ai(suite: Suite, case: Case, trace: dict) -> dict:
    if trace["run_error"] is not None:
        return grade(suite, case, trace)
    code = grade(suite, case, trace) if case.expected else {"keywords": check_keywords(case, trace), "status": None}
    given, wanted = (trace.get("judgement") or {"scores": {}})["scores"], metrics(suite)
    scores = [{k: m[k] for k in ("id", "title", "title_vi", "threshold")} | given[m["id"]]
              | {"passed": given[m["id"]]["score"] >= m["threshold"]} for m in wanted if m["id"] in given]
    failed = [s["id"] for s in scores if not s["passed"]]
    note = None
    if trace["outdated"]:
        status, note = st.UNDETERMINED, trace["outdated"]
    elif len(scores) < len(wanted):
        status, note = st.UNDETERMINED, NOT_JUDGED
    elif trace["interrupted"] and failed == ["task_completion"]:
        status, note = st.UNDETERMINED, trace["interrupted"]
    else:
        status = st.FAIL if failed else st.PASS
    return {**code, "judge": scores, "code_status": code["status"], "status": status, "note": note,
            "false_green": bool(code["keywords"]["passed"]) and status == st.FAIL, "needs_rerun": trace["outdated"] is not None}


def agreement(traces: list[dict]) -> dict | None:
    """AI against code, over the runs that both could decide. None when no case has an expected result."""
    sides = (st.PASS, st.FAIL)
    both = [t for t in traces if t["grade"]["status"] in sides and t["grade"].get("code_status") in sides]
    if not both:
        return None

    def where(ai: str, code: str) -> list[dict]:
        return [{"id": t["case_id"], "run": t["run"]} for t in both
                if (t["grade"]["status"], t["grade"]["code_status"]) == (ai, code)]

    return {"compared": len(both), "both_pass": len(where(st.PASS, st.PASS)), "both_fail": len(where(st.FAIL, st.FAIL)),
            "ai_missed": where(st.PASS, st.FAIL), "ai_blamed": where(st.FAIL, st.PASS),
            "words_unchecked": sum(not t["grade"]["claims"]["checked"] for t in both)}
