"""Read results.json files saved before the core was split off (no "format" field)."""
from __future__ import annotations

from collections import Counter

from agenteval.core.results import summarize
from agenteval.core.runner import regrade_one
from agenteval.core.suite import Case, Suite
from agenteval.core.trace import check_trace
from agenteval.domains.booking.conversation import to_trace
from agenteval.domains.booking.scenario import TABLE, scenario


def is_legacy(results: dict) -> bool:
    return "format" not in results and "case_set" in results


def upgrade_case(old: dict) -> dict:
    expected = old["expected"]
    return {"id": old["id"], "title": old.get("title_vi") or old["description"], "description": old["description"],
            "expected": {"final_state": {TABLE: expected["L1_final_appointments"]},
                         "required_actions": expected["L2_required_actions"]},
            "keywords": expected["L0_keywords"],
            "scenario": {k: old[k] for k in ("customer", "initial_appointments", "customer_script")}}


def _same(a: Case, b: Case) -> bool:
    return (a.expected, a.keywords, scenario(a)) == (b.expected, b.keywords, scenario(b))


def upgrade_run(suite: Suite, old: dict) -> dict:
    common = {k: old[k] for k in ("case_id", "run", "attempts", "usage")}
    if old.get("run_error"):
        return check_trace({**common, "run_error": old["run_error"]})
    # The old "before" also held what other customers booked during the conversation.
    others = Counter((a["time"], a["customer"]) for e in old["events"] if e["kind"] == "others_book"
                     for a in e["content"]["appointments"])
    before = []
    for a in old["appointments_before"]:
        if others[a["time"], a["customer"]]:
            others[a["time"], a["customer"]] -= 1
        else:
            before.append(a)
    record = {**old, "before": before, "after": old["appointments_after"]}
    return check_trace({**common, **to_trace(scenario(suite.case(old["case_id"])), record)})


def upgrade(old: dict, current: Suite, domain) -> dict:
    """The same runs in today's format, graded with the rules of `current` but against the cases saved with them."""
    base = {**current.model_dump(mode="json"), "scenario": {"now": old["case_set"]["environment"]["now"]}}
    suite = Suite.model_validate({**base, "cases": [upgrade_case(c) for c in old["case_set"]["cases"]]})
    # A case that has not changed since is taken from the current suite, so that the two can be compared.
    today = {c.id: c for c in current.cases}
    suite.cases = [today[c.id] if c.id in today and _same(c, today[c.id]) else c for c in suite.cases]
    traces = {c["id"]: [upgrade_run(suite, t) for t in c["runs"]] for c in old["cases"]}
    for case in suite.cases:
        for t in traces[case.id]:
            regrade_one(domain, suite, case, t)
    meta = {"suite": suite.name, **{k: old["meta"][k] for k in ("agent", "runs", "model", "effort", "agent_config", "started_at")}}
    return summarize(suite, meta, traces)
