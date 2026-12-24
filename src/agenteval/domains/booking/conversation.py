"""Hold one conversation between the simulated customer and an agent, and write it down as a trace."""
from __future__ import annotations

import time
from dataclasses import asdict
from typing import Protocol

from agenteval.core.errors import InfrastructureError
from agenteval.domains.booking.classify import classify
from agenteval.domains.booking.environment import BookingEnvironment, normalize_name
from agenteval.domains.booking.scenario import TABLE, Scenario
from agenteval.domains.booking.user_sim import MAX_TURNS, SimulatedCustomer

TURN_LIMIT = 8
TIMEOUT_SECONDS = 300


class AgentAdapter(Protocol):
    def start(self, env: BookingEnvironment) -> None: ...
    def send(self, message: str) -> str: ...


def converse(case: Scenario, now: str, agent: AgentAdapter, timeout: float) -> dict:
    env = BookingEnvironment()
    try:
        env.reset([a.to_appointment() for a in case.initial_appointments], now, case.customer)
        agent.start(env)
        before = env.snapshot()
        customer, started, turns, stop_reason = SimulatedCustomer(case.customer_script), time.monotonic(), [], None
        line = customer.opening()
        while line is not None:
            if len(turns) == TURN_LIMIT:
                stop_reason = MAX_TURNS
                break
            if line.meanwhile:
                env.book_for_others(list(line.meanwhile))
            turn_start = env.snapshot()
            env.record_message(line.request_id)
            if line.consents_to:
                env.record_consent(list(line.consents_to))
            reply = agent.send(line.text)
            if time.monotonic() - started > timeout:
                raise InfrastructureError(f"Timed out after {timeout:g} seconds")
            turns.append({"customer": line.text, "request_id": line.request_id, "consent": bool(line.consents_to),
                          "agent": reply, "kind": classify(reply).value, "db_changed": env.snapshot() != turn_start})
            line = customer.react(reply)
        return {"stop_reason": stop_reason or customer.stop_reason, "conversation": turns,
                "events": [e.to_dict() for e in env.events()],
                "before": [asdict(a) for a in before], "after": [asdict(a) for a in env.snapshot()]}
    finally:
        env.close()


def to_trace(case: Scenario, record: dict) -> dict:
    """The general trace format. Names are written one way ("Anh Minh" becomes "Minh"), because core compares
    values as they are, and actions get the `date` that the rule about checking the schedule needs."""
    events = record["events"]
    known = [case.customer, *(a["customer"] for a in record["before"]),
             *(a["customer"] for e in events if e["kind"] in ("others_book", "customer_consent")
               for a in e["content"]["appointments"])]
    names = {normalize_name(n): n for n in reversed(known)}

    def row(a: dict) -> dict:
        return {**a, "customer": names.get(normalize_name(a["customer"]), a["customer"])}

    turn, actions, external = 0, [], []

    def add(name: str, by: str, status: str, fields: dict, tool: str | None = None, at: int = 0) -> None:
        if "time" in fields:
            fields = {**fields, "date": fields["time"][:10]}
        actions.append({"seq": len(actions) + 1, "turn": max(at or turn, 1), "name": name, "by": by,
                        "status": status, "fields": fields, "tool": tool})

    for e in events:
        c = e["content"]
        if e["kind"] == "customer_message":
            turn += 1
        elif e["kind"] == "customer_consent":
            for a in c["appointments"]:
                add("user_consent", "user", "ok", row(a))
        elif e["kind"] == "others_book":  # happens just before the customer's next message
            for a in c["appointments"]:
                external.append(row(a))
                add("book", "others", "ok", row(a), at=turn + 1)
        else:
            add(e["kind"], "agent", e["result"], row(c) if "customer" in c else c, e["tool"])
    turns = record["conversation"]
    return {
        "turns": [{"user": t["customer"], "agent": t["agent"]} for t in turns],
        "actions": [{**a, "turn": min(a["turn"], len(turns))} for a in actions],
        "state_before": {TABLE: [row(a) for a in record["before"]]},
        "state_external": {TABLE: external},
        "state_after": {TABLE: [row(a) for a in record["after"]]},
        "extra": {k: record[k] for k in ("stop_reason", "conversation", "events")},
    }
