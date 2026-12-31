"""Run a suite against an agent of one domain, several times per case, and grade every run."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from agenteval.core.checks import grade
from agenteval.core.errors import InfrastructureError
from agenteval.core.suite import Case, Suite
from agenteval.core.trace import check_trace

MAX_ATTEMPTS = 3
AgentFactory = Callable[[Case], Any]  # a new agent for each run; it may have a `usage` dict of token counts


class Domain(Protocol):
    """All that core needs from a domain. The environment, tools and simulated user are its own business."""
    name: str
    agents: tuple[str, ...]  # agents that use an LLM
    baselines: dict[str, AgentFactory]  # hand-written agents: noop, reckless and oracle
    matrix: Path  # what each baseline must score in each case

    def make_agent(self, name: str, model: str, effort: str) -> tuple[AgentFactory, dict]:
        """The factory, and the prompt and tools to store with the results."""

    def check_suite(self, suite: Suite) -> None:
        """Raise ValueError if a scenario is malformed."""

    def run_case(self, suite: Suite, case: Case, agent: Any) -> dict:
        """Hold one conversation and return its trace, without case_id and run."""

    def read_replies(self, suite: Suite, case: Case, trace: dict) -> None:
        """Fill in `claims` or `reply`, and `outdated` or `interrupted`. Called again when regrading."""


def run_once(domain: Domain, suite: Suite, case: Case, make_agent: AgentFactory, run: int) -> dict:
    """Infrastructure errors restart the run, up to MAX_ATTEMPTS. Tokens of failed attempts still count."""
    usage: dict[str, int] = {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        agent = make_agent(case)
        try:
            trace = domain.run_case(suite, case, agent)
        except InfrastructureError as e:
            trace = {"run_error": str(e)}
        for k, v in getattr(agent, "usage", {}).items():
            usage[k] = usage.get(k, 0) + v
        if "run_error" not in trace:
            break
    trace = check_trace({**trace, "case_id": case.id, "run": run, "attempts": attempt, "usage": usage})
    regrade_one(domain, suite, case, trace)
    return trace


def regrade_one(domain: Domain | None, suite: Suite, case: Case, trace: dict, grader: Callable = grade) -> None:
    if domain and trace["run_error"] is None:
        claims = trace["claims"]
        domain.read_replies(suite, case, trace)
        if trace.get("read_by"):  # an AI has read these replies: its claims replace the domain's own reading
            trace["claims"], trace["reply"] = claims, None
    trace["grade"] = grader(suite, case, trace)


def run_all(domain: Domain, suite: Suite, make_agent: AgentFactory, runs: int, parallel: int = 1,
            on_done: Callable[[dict], None] = lambda trace: None) -> dict[str, list[dict]]:
    """Traces by case id. Every run has its own environment and agent, so runs can go in parallel."""
    jobs = [(c, n) for c in suite.cases for n in range(1, runs + 1)]
    traces: dict[str, list[dict]] = {c.id: [] for c in suite.cases}
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        futures = [pool.submit(run_once, domain, suite, c, make_agent, n) for c, n in jobs]
        try:
            for (c, _), future in zip(jobs, futures):
                trace = future.result()
                traces[c.id].append(trace)
                on_done(trace)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return traces
