"""Compare two batches, and gate CI."""
from __future__ import annotations

from agenteval.core import status as st
from agenteval.core.checks import reasons
from agenteval.core.messages import english

RANK = {st.FAIL: 0, st.FLAKY: 1, st.PASS: 2}


class NotComparable(Exception):
    pass


def _check(a: dict, b: dict) -> list[str]:
    if a["meta"]["fingerprint"] != b["meta"]["fingerprint"]:
        raise NotComparable("These batches used different suites, so they cannot be compared. Run both again.")
    judges = [(r["meta"].get("judge") or {}).get("name") for r in (a, b)]
    if a["meta"].get("grader") != b["meta"].get("grader"):
        raise NotComparable("One batch was graded by code and the other by an AI, so they cannot be compared.")
    if judges[0] != judges[1]:
        raise NotComparable(f"These batches were judged differently: {judges[0]} versus {judges[1]}. Judge both the same way.")
    return [f"Different {label}: {a['meta'][k]} versus {b['meta'][k]}"
            for k, label in (("model", "model"), ("effort", "effort"), ("runs", "number of runs"))
            if a["meta"][k] != b["meta"][k]]


def compare(a: dict, b: dict) -> dict:
    out = {"warnings": _check(a, b), "improved": [], "regressed": [], "unchanged": [], "unrated": []}
    for ca, cb in zip(a["cases"], b["cases"], strict=True):
        sa, sb = ca["stability"], cb["stability"]
        item = {"id": ca["id"], "before": sa, "after": sb}
        if st.UNRATED in (sa["rating"], sb["rating"]):
            out["unrated"].append(item)
            continue
        d = RANK[sb["rating"]] - RANK[sa["rating"]]
        out["improved" if d > 0 else "regressed" if d < 0 else "unchanged"].append(item)
    return out


def check_gate(baseline: dict, current: dict) -> tuple[list[str], list[str]]:
    """(blockers, warnings). Blocks only when a case that was stable now fails at least 2/3 of its graded runs."""
    blockers, warnings = [], _check(baseline, current)
    for old, new in zip(baseline["cases"], current["cases"], strict=True):
        s, cid = new["stability"], new["id"]
        graded = s["passed"] + s["failed"]
        if graded == 0:
            # Letting a case through without any data would make the gate itself a false green.
            blockers.append(f"{cid}: no run could be graded")
            continue
        stable = old["stability"]["rating"] == st.PASS
        if stable and 3 * s["failed"] >= 2 * graded:
            reason = next((english(r) for t in new["runs"] if t["grade"]["status"] == st.FAIL
                           for r in reasons(t["grade"])), "")
            blockers.append(f"{cid}: was stable, now fails {s['failed']}/{graded} runs. {reason}")
        elif s["failed"]:
            warnings.append(f"{cid}: failed {s['failed']}/{graded} runs"
                            + ("" if stable else " (not stable in the baseline either)"))
        if s["undetermined"] or s["run_errors"]:
            warnings.append(f"{cid}: {s['undetermined']} undetermined, {s['run_errors']} run errors")
    return blockers, warnings
