"""An old-style check that only looks for keywords in the final reply. A reference point, nothing more."""
from agenteval.core.suite import Case


def check_keywords(case: Case, trace: dict) -> dict:
    if not case.keywords:
        return {"passed": None}
    reply = trace["turns"][-1]["agent"].lower()
    return {"passed": any(k.lower() in reply for k in case.keywords)}
