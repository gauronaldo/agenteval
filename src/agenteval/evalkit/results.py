"""Summarize, save, load, regrade and repair the results of a batch."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from agenteval.evalkit.graders import grade
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.graders.l3_stability import grade_l3
from agenteval.evalkit.runner import AgentFactory, run_once
from agenteval.evalkit.schema import CaseSet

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


def make_meta(case_set: CaseSet, agent: str, runs: int, model: str | None, effort: str | None, config: dict) -> dict:
    return {"agent": agent, "runs": runs, "model": model, "effort": effort, "agent_config": config,
            "simulated_now": case_set.environment.now, "case_set_fingerprint": case_set.fingerprint(),
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}


def summarize(case_set: CaseSet, meta: dict, traces: dict[str, list[dict]]) -> dict:
    everything = [t for ts in traces.values() for t in ts]
    usage: dict[str, int] = {}
    for t in everything:
        _add_usage(usage, t["usage"])
    cases = [{"id": c.id, "description": c.description, "L3": grade_l3(traces[c.id]), "runs": traces[c.id]}
             for c in case_set.cases]
    ratings = [c["L3"]["rating"] for c in cases]
    statuses = [t["grade"]["status"] for t in everything]
    return {
        "meta": {**meta, "usage": usage, "cost_usd": cost_usd(meta["model"], usage)},
        "summary": {
            "cases": len(cases),
            # A fair reference point: L0 must also pass in every run for the case to count.
            "L0_passed": sum(all(t["grade"].get("L0", {}).get("passed") for t in c["runs"]) for c in cases),
            "stable_pass": ratings.count(st.PASS),
            "flaky": ratings.count(st.FLAKY),
            "unrated": ratings.count(st.UNRATED),
            "false_green_cases": [c["id"] for c in cases if c["L3"]["false_greens"]],
            "undetermined_runs": statuses.count(st.UNDETERMINED),
            "run_errors": statuses.count(st.RUN_ERROR),
            "blocked_actions": sum(t.get("blocked_count", 0) for t in everything),
        },
        "case_set": case_set.model_dump(mode="json"),
        "cases": cases,
    }


def _unpack(results: dict) -> tuple[CaseSet, dict[str, list[dict]]]:
    return CaseSet.model_validate(results["case_set"]), {c["id"]: c["runs"] for c in results["cases"]}


def regrade(results: dict) -> dict:
    """Grade the saved traces again, against the case set saved with them. Does not call the agent."""
    case_set, traces = _unpack(results)
    for case in case_set.cases:
        for t in traces[case.id]:
            t["grade"] = grade(case, t, case_set.environment.now)
    return summarize(case_set, results["meta"], traces)


def count_incomplete(results: dict) -> int:
    return sum(t["grade"]["needs_rerun"] for c in results["cases"] for t in c["runs"])


def rerun_incomplete(results: dict, make_agent: AgentFactory) -> dict:
    """Repeat only the runs that errored or whose conversation is no longer valid."""
    case_set, traces = _unpack(results)
    for case in case_set.cases:
        for i, old in enumerate(traces[case.id]):
            if old["grade"]["needs_rerun"]:
                new = run_once(case, case_set.environment.now, make_agent, old["run"])
                _add_usage(new["usage"], old["usage"])  # money spent on the old run still counts
                traces[case.id][i] = new
    return summarize(case_set, results["meta"], traces)


def save(results: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load(path: str | Path) -> dict:
    p = Path(path)
    return json.loads((p / "results.json" if p.is_dir() else p).read_text(encoding="utf-8"))
