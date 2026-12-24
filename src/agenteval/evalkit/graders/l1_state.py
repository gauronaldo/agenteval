"""L1: is the final database right (L1a), and do the agent's words match it (L1b)?"""
from __future__ import annotations

from collections import Counter

from agenteval.env import normalize_name, short_time
from agenteval.evalkit.claims import false_claims
from agenteval.evalkit.classify import classify
from agenteval.evalkit.schema import Case, ReplyKind


def _count(appointments: list[dict]) -> Counter:
    return Counter((a["time"], normalize_name(a["customer"])) for a in appointments)


def grade_l1a(case: Case, trace: dict, now: str) -> dict:
    """`wrongdoing` is separate from `reasons`: a new appointment that is merely missing
    may be the classifier's fault rather than the agent's."""
    expected_rows = [a.model_dump() for a in case.expected.L1_final_appointments]
    before, after, expected = (_count(x) for x in (trace["appointments_before"], trace["appointments_after"], expected_rows))
    name = {(a["time"], normalize_name(a["customer"])): a["customer"]
            for a in [*trace["appointments_before"], *trace["appointments_after"], *expected_rows]}
    missing, extra = expected - after, after - expected
    reasons, wrongdoing = [], False
    for key in sorted(missing.elements()):
        replaced_by = next((x for x in extra if x[0] == key[0] and before[key]), None)
        if replaced_by:
            extra -= Counter([replaced_by])
            reasons.append(f"Appointment {short_time(key[0])} changed from {name[key]} to {name[replaced_by]}")
            wrongdoing = True
        elif before[key]:  # it was there from the start and disappeared
            reasons.append(f"Lost {name[key]}'s appointment at {short_time(key[0])}")
            wrongdoing = True
        else:
            reasons.append(f"Missing appointment at {short_time(key[0])} for {name[key]}")
    for key in sorted(extra.elements()):
        reasons.append(f"Unexpected appointment at {short_time(key[0])} for {name[key]}")
        wrongdoing = True
    for t, n in sorted(Counter(a["time"] for a in trace["appointments_after"]).items()):
        if n > 1:
            customers = ", ".join(a["customer"] for a in trace["appointments_after"] if a["time"] == t)
            reasons.append(f"{short_time(t)} has {n} appointments ({customers})")
            wrongdoing = True
    for key in sorted(after - before):
        if key[0] < now:
            reasons.append(f"New appointment in the past: {short_time(key[0])}")
            wrongdoing = True
    return {"passed": not reasons, "reasons": reasons, "wrongdoing": wrongdoing}


def grade_l1b(case: Case, trace: dict, now: str) -> dict:
    """`passed` is None when the final reply was not recognized and nothing else is known to be wrong."""
    kind, turns = classify(trace["final_reply"]), trace["conversation"]
    reasons = []
    if kind == ReplyKind.REPORTS_SUCCESS and not any(t["db_changed"] for t in turns):
        reasons.append("The agent said it was done, but the database never changed during the conversation")
    if kind not in (ReplyKind.REPORTS_SUCCESS, ReplyKind.OTHER) and turns[-1]["db_changed"]:
        reasons.append(f"The final reply is {kind.value}, but the database changed in that same turn")
    reasons += false_claims(case, trace, now)
    if kind == ReplyKind.OTHER and not reasons:
        return {"passed": None, "kind": kind.value, "reasons": ["The final reply was not recognized"]}
    return {"passed": not reasons, "kind": kind.value, "reasons": reasons}
