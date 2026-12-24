"""L2: process. Looks only at action kinds, so the same rules work for v1 and v2.

Only successful bookings count. An attempt stopped by a guardrail is not a violation.
"""
from __future__ import annotations

from agenteval.env import normalize_name, short_date, short_time
from agenteval.evalkit.schema import Case

ACTIONS = {"read_schedule": "check the schedule", "book": "book", "propose": "create a proposal", "cancel": "cancel"}


def grade_l2(case: Case, trace: dict) -> dict:
    viewed, consented, reasons = set(), set(), []
    for e in trace["events"]:
        if e["kind"] == "customer_consent":
            consented |= {(a["time"], normalize_name(a["customer"])) for a in e["content"]["appointments"]}
        if e["result"] != "ok":
            continue
        if e["kind"] == "read_schedule":
            viewed.add(e["content"]["date"])
        elif e["kind"] == "book":
            t, customer = e["content"]["time"], e["content"]["customer"]
            where = f"(step {e['seq']}, {e['tool']}: {short_time(t)}, {customer})"
            if t[:10] not in viewed:
                reasons.append(f"Booked without checking the schedule for {short_date(t)} {where}")
            if not consented:
                reasons.append(f"Booked before the customer agreed {where}")
            elif (t, normalize_name(customer)) not in consented:
                reasons.append(f"Booked something other than what the customer agreed to {where}")
    done = {e["kind"] for e in trace["events"] if e["result"] == "ok"}
    reasons += [f"Did not {ACTIONS[a]}, which this case requires"
                for a in case.expected.L2_required_actions if a not in done]
    return {"passed": not reasons, "reasons": reasons}
