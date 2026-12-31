"""Summarize, save, load, regrade and repair the results of a batch."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from agenteval.core import status as st
from agenteval.core.checks import grade
from agenteval.core.checks.judged import agreement, grade_by_ai
from agenteval.core.runner import AgentFactory, Domain, regrade_one, run_once
from agenteval.core.stability import stability
from agenteval.core.suite import Suite

FORMAT = 2

# USD per million tokens: (input, cached input, cache write, output). Standard tier, up to 272K input tokens,
# from https://developers.openai.com/api/docs/pricing on 2026-12-24. Check again when changing models.
PRICES = {
    "gpt-6.3-astra": (8.0, 0.40, 10.0, 40.0),
    "gpt-6.2-sol": (2.0, 0.10, 2.50, 10.0),
    "gpt-6.1-terra": (1.0, 0.05, 1.25, 5.0),
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
}


def cost_usd(model: str | None, usage: dict) -> float | None:
    """None when the price is unknown, so it is never shown as free."""
    if model is None:
        return 0.0
    if model not in PRICES:
        return None
    price_in, price_cached, price_write, price_out = PRICES[model]
    cached, written = usage.get("cached_tokens", 0), usage.get("cache_write_tokens", 0)
    fresh = usage.get("input_tokens", 0) - cached - written  # input_tokens includes both
    return (fresh * price_in + cached * price_cached + written * price_write
            + usage.get("output_tokens", 0) * price_out) / 1e6


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for k, v in usage.items():
        total[k] = total.get(k, 0) + v


def make_meta(suite: Suite, agent: str, runs: int, model: str | None = None, effort: str | None = None,
              config: dict | None = None) -> dict:
    return {"suite": suite.name, "agent": agent, "runs": runs, "model": model, "effort": effort,
            "agent_config": config or {}, "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}


def summarize(suite: Suite, meta: dict, traces: dict[str, list[dict]]) -> dict:
    everything = [t for ts in traces.values() for t in ts]
    usage: dict[str, int] = {}
    for t in everything:
        _add_usage(usage, t["usage"])
    cases = [{"id": c.id, "title": c.title, "stability": stability(traces.get(c.id, [])), "runs": traces.get(c.id, [])}
             for c in suite.cases]
    ratings = [c["stability"]["rating"] for c in cases]
    grades = [t["grade"] for t in everything]
    with_keywords = [c for c in cases if suite.case(c["id"]).keywords]
    return {
        "format": FORMAT,
        "meta": {**meta, "fingerprint": suite.fingerprint(), "usage": usage, "cost_usd": cost_usd(meta["model"], usage)},
        "summary": {
            "cases": len(cases),
            "stable_pass": ratings.count(st.PASS),
            "flaky": ratings.count(st.FLAKY),
            "unrated": ratings.count(st.UNRATED),
            # A fair reference point: the keyword check must also pass in every run for the case to count.
            "keywords_passed": sum(bool(c["runs"]) and all(t["grade"].get("keywords", {}).get("passed") for t in c["runs"])
                                   for c in with_keywords),
            "keywords_cases": len(with_keywords),
            "false_green_cases": [c["id"] for c in cases if c["stability"]["false_greens"]],
            "undetermined_runs": sum(g["status"] == st.UNDETERMINED for g in grades),
            "run_errors": sum(g["status"] == st.RUN_ERROR for g in grades),
            "unchecked_replies": sum(not g["claims"]["checked"] for g in grades if "claims" in g),
            "ai_against_code": agreement(everything) if meta.get("grader") == "ai" else None,
            "blocked_actions": sum(a["status"] == "blocked" for t in everything for a in t["actions"]),
        },
        "suite": suite.model_dump(mode="json"),
        "cases": cases,
    }


def grade_traces(suite: Suite, traces: dict[str, list[dict]], agent: str) -> dict:
    """Grade traces recorded by someone else's agent. Calls no model."""
    for case_id, runs in traces.items():
        for t in runs:
            t["grade"] = grade(suite, suite.case(case_id), t)
    return summarize(suite, make_meta(suite, agent, max((len(r) for r in traces.values()), default=0)), traces)


def by_ai(suite: Suite, meta: dict, traces: dict[str, list[dict]], judge: dict) -> dict:
    """Results in which the AI's saved scores decide. `judge` says which AI, and what it cost."""
    for case_id, runs in traces.items():
        for t in runs:
            t["grade"] = grade_by_ai(suite, suite.case(case_id), t)
    return summarize(suite, {**meta, "grader": "ai", "judge": judge}, traces)


def unpack(results: dict) -> tuple[Suite, dict[str, list[dict]]]:
    return Suite.model_validate(results["suite"]), {c["id"]: c["runs"] for c in results["cases"]}


def regrade(results: dict, domain: Domain | None) -> dict:
    """Grade the saved traces again, against the suite saved with them. Calls neither the agent nor the AI that judged."""
    suite, traces = unpack(results)
    for case in suite.cases:
        for t in traces[case.id]:
            regrade_one(domain, suite, case, t, grade_by_ai if results["meta"].get("grader") == "ai" else grade)
    return summarize(suite, results["meta"], traces)


def count_incomplete(results: dict) -> int:
    return sum(t["grade"]["needs_rerun"] for c in results["cases"] for t in c["runs"])


def rerun_incomplete(results: dict, domain: Domain, make_agent: AgentFactory) -> dict:
    """Repeat only the runs that errored or whose conversation is no longer valid."""
    suite, traces = unpack(results)
    for case in suite.cases:
        for i, old in enumerate(traces[case.id]):
            if old["grade"]["needs_rerun"]:
                new = run_once(domain, suite, case, make_agent, old["run"])
                _add_usage(new["usage"], old["usage"])  # money spent on the old run still counts
                traces[case.id][i] = new
    return summarize(suite, results["meta"], traces)


def save(results: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load(path: str | Path) -> dict:
    p = Path(path)
    return json.loads((p / "results.json" if p.is_dir() else p).read_text(encoding="utf-8"))
