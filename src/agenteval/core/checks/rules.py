"""Did the agent follow the process? Only actions that really happened count: an attempt stopped by a
guardrail is not a violation."""
from __future__ import annotations

from agenteval.core.errors import InvalidTrace
from agenteval.core.suite import Case, Suite, plain


def _satisfied(done: list[dict], rule, action: dict) -> bool:
    return any(d["name"] == rule.require
               and all(f in d["fields"] and plain(d["fields"][f]) == plain(action["fields"][f]) for f in rule.same)
               for d in done)


def check_rules(suite: Suite, case: Case, trace: dict) -> dict:
    done, reasons = [], []
    for a in sorted(trace["actions"], key=lambda a: a["seq"]):
        if a["status"] != "ok" or a["by"] == "others":
            continue
        for rule in suite.rules:
            if a["by"] != "agent" or a["name"] != rule.before:
                continue
            if absent := [f for f in rule.same if f not in a["fields"]]:
                # Treating this as "nothing to compare" would let the agent through without a check.
                raise InvalidTrace(f"action '{a['name']}' has no field '{absent[0]}', which rule '{rule.id}' compares")
            if not _satisfied(done, rule, a):
                reasons.append({"code": "rule", "rule": rule.id, "title": rule.title, "require": rule.require, "action": a})
        done.append(a)
    names = {a["name"] for a in done if a["by"] == "agent"}
    reasons += [{"code": "not_done", "action": n} for n in case.expected.required_actions if n not in names]
    reasons += [{"code": "forbidden", "action": n} for n in case.expected.forbidden_actions if n in names]
    return {"passed": not reasons, "reasons": reasons}


def unused_rules(suite: Suite, traces: list[dict]) -> list[str]:
    """Rules whose `before` action appears in no trace: either nothing to check, or a typo in the name."""
    names = {a["name"] for t in traces for a in t["actions"]}
    return [r.id for r in suite.rules if r.before not in names]
