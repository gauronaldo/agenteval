"""L3: stability over n runs."""
from math import comb

from agenteval.evalkit.graders import status as st


def pass_k(c: int, n: int, k: int) -> float:
    """Estimated chance that k runs all pass, given c passes out of n observed runs."""
    return comb(c, k) / comb(n, k)


def grade_l3(runs: list[dict]) -> dict:
    statuses = [r["grade"]["status"] for r in runs]
    n, c = len(statuses), statuses.count(st.PASS)
    undetermined, errors = statuses.count(st.UNDETERMINED), statuses.count(st.RUN_ERROR)
    out = {"n": n, "passed": c, "failed": statuses.count(st.FAIL), "undetermined": undetermined, "run_errors": errors,
           "false_greens": sum(r["grade"]["false_green"] for r in runs)}
    if undetermined or errors or not n:
        return {**out, "rating": st.UNRATED, "pass_rate": None, "pass_k": None}
    rating = st.PASS if c == n else st.FLAKY if c else st.FAIL
    return {**out, "rating": rating, "pass_rate": c / n, "pass_k": {str(k): pass_k(c, n, k) for k in range(1, n + 1)}}
