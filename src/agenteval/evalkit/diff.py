"""Compare two batches, and gate CI."""
from __future__ import annotations

from agenteval.evalkit.graders import status as st

RANK = {st.FAIL: 0, st.FLAKY: 1, st.PASS: 2}


class NotComparable(Exception):
    pass


def _check(a: dict, b: dict) -> list[str]:
    if a["meta"]["case_set_fingerprint"] != b["meta"]["case_set_fingerprint"]:
        raise NotComparable("These batches used different case sets, so they cannot be compared. Run both again.")
    return [f"Different {label}: {a['meta'][k]} versus {b['meta'][k]}"
            for k, label in (("model", "model"), ("effort", "effort"), ("runs", "number of runs"))
            if a["meta"][k] != b["meta"][k]]


def compare(a: dict, b: dict) -> dict:
    out = {"warnings": _check(a, b), "improved": [], "regressed": [], "unchanged": [], "unrated": []}
    for ca, cb in zip(a["cases"], b["cases"], strict=True):
        la, lb = ca["L3"], cb["L3"]
        item = {"id": ca["id"], "before": la, "after": lb}
        if st.UNRATED in (la["rating"], lb["rating"]):
            out["unrated"].append(item)
            continue
        d = RANK[lb["rating"]] - RANK[la["rating"]]
        out["improved" if d > 0 else "regressed" if d < 0 else "unchanged"].append(item)
    return out


def check_gate(baseline: dict, current: dict) -> tuple[list[str], list[str]]:
    """(blockers, warnings). Blocks only when a case that was stable now fails at least 2/3 of its graded runs."""
    blockers, warnings = [], _check(baseline, current)
    for old, new in zip(baseline["cases"], current["cases"], strict=True):
        l3, cid = new["L3"], new["id"]
        graded = l3["passed"] + l3["failed"]
        if graded == 0:
            # Letting a case through without any data would make the gate itself a false green.
            blockers.append(f"{cid}: no run could be graded")
            continue
        stable = old["L3"]["rating"] == st.PASS
        if stable and 3 * l3["failed"] >= 2 * graded:
            reason = next((r for t in new["runs"] if t["grade"]["status"] == st.FAIL
                           for r in t["grade"]["L1"]["reasons"] + t["grade"]["L2"]["reasons"]), "")
            blockers.append(f"{cid}: was stable, now fails {l3['failed']}/{graded} runs. {reason}")
        elif l3["failed"]:
            warnings.append(f"{cid}: failed {l3['failed']}/{graded} runs"
                            + ("" if stable else " (not stable in the baseline either)"))
        if l3["undetermined"] or l3["run_errors"]:
            warnings.append(f"{cid}: {l3['undetermined']} undetermined, {l3['run_errors']} run errors")
    return blockers, warnings
