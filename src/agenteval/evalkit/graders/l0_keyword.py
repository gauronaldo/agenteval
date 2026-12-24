"""L0: old-style check that only looks for keywords in the final reply. A reference point, nothing more."""
from agenteval.evalkit.schema import Case


def grade_l0(case: Case, trace: dict) -> dict:
    reply = trace["final_reply"].lower()
    return {"passed": any(k.lower() in reply for k in case.expected.L0_keywords)}
