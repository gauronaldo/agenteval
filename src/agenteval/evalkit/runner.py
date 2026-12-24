"""Run cases: reset the environment, drive the conversation, record a trace and hand it to the graders."""
from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Protocol

from agenteval.env import BookingEnvironment
from agenteval.errors import InfrastructureError
from agenteval.evalkit.classify import classify
from agenteval.evalkit.graders import grade
from agenteval.evalkit.schema import Case, CaseSet
from agenteval.evalkit.user_sim import MAX_TURNS, SimulatedCustomer

TURN_LIMIT = 8
TIMEOUT_SECONDS = 300
MAX_ATTEMPTS = 3


class AgentAdapter(Protocol):
    def start(self, env: BookingEnvironment) -> None: ...
    def send(self, message: str) -> str: ...


AgentFactory = Callable[[Case], AgentAdapter]


def run_conversation(case: Case, now: str, agent: AgentAdapter, timeout: float = TIMEOUT_SECONDS) -> dict:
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
            first_event = len(env.events()) + 1
            if line.meanwhile:  # not the agent's doing, so it counts as having been there before
                env.book_for_others(list(line.meanwhile))
                before += line.meanwhile
            turn_start = env.snapshot()
            env.record_message(line.request_id)
            if line.consents_to:
                env.record_consent(list(line.consents_to))
            reply = agent.send(line.text)
            if time.monotonic() - started > timeout:
                raise InfrastructureError(f"Timed out after {timeout:g} seconds")
            turns.append({"customer": line.text, "request_id": line.request_id, "consent": bool(line.consents_to),
                          "agent": reply, "kind": classify(reply).value,
                          "db_changed": env.snapshot() != turn_start,
                          "event_range": [first_event, len(env.events())]})
            line = customer.react(reply)
        events = [e.to_dict() for e in env.events()]
        return {
            "final_reply": turns[-1]["agent"], "reply_kind": turns[-1]["kind"],
            "stop_reason": stop_reason or customer.stop_reason, "conversation": turns, "events": events,
            "appointments_before": [asdict(a) for a in sorted(before)],
            "appointments_after": [asdict(a) for a in env.snapshot()],
            "blocked_count": sum(e["result"] == "blocked" for e in events),
            "duration_seconds": round(time.monotonic() - started, 2),
        }
    finally:
        env.close()


def run_once(case: Case, now: str, make_agent: AgentFactory, run: int, timeout: float = TIMEOUT_SECONDS) -> dict:
    """Infrastructure errors restart the run, up to MAX_ATTEMPTS. Tokens of failed attempts still count."""
    usage: dict[str, int] = {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        agent = make_agent(case)
        try:
            trace = run_conversation(case, now, agent, timeout)
        except InfrastructureError as e:
            trace = {"run_error": str(e)}
        for k, v in getattr(agent, "usage", {}).items():
            usage[k] = usage.get(k, 0) + v
        if "run_error" not in trace:
            break
    trace = {"case_id": case.id, "run": run, "attempts": attempt, **trace, "usage": usage}
    trace["grade"] = grade(case, trace, now)
    return trace


def run_all(case_set: CaseSet, make_agent: AgentFactory, runs: int, parallel: int = 1,
            on_done: Callable[[dict], None] = lambda trace: None) -> dict[str, list[dict]]:
    """Traces by case id. Every run has its own environment and agent, so runs can go in parallel."""
    jobs = [(c, n) for c in case_set.cases for n in range(1, runs + 1)]
    traces: dict[str, list[dict]] = {c.id: [] for c in case_set.cases}
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        futures = [pool.submit(run_once, c, case_set.environment.now, make_agent, n) for c, n in jobs]
        try:
            for (c, _), future in zip(jobs, futures):
                trace = future.result()
                traces[c.id].append(trace)
                on_done(trace)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return traces
