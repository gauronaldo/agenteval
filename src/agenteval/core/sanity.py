"""Run a domain's three hand-written agents and compare every cell with its expected matrix."""
from __future__ import annotations

from agenteval.core import status as st
from agenteval.core.runner import Domain, run_all
from agenteval.core.suite import Suite


def _cell(grade: dict, layer: str) -> bool:
    layers = ("state", "claims", "rules")
    if not layer:  # the oracle column: every layer must pass
        return grade["status"] == st.PASS and all(grade[x]["passed"] for x in layers)
    return bool(grade[layer]["passed"])


def check_matrix(domain: Domain, suite: Suite, matrix: dict) -> tuple[list[str], dict[str, list[bool]], list[str]]:
    """Return (column names, actual results, mismatches)."""
    traces = {name: run_all(domain, suite, agent, runs=1) for name, agent in domain.baselines.items()}
    actual, mismatches = {}, []
    word = {True: "pass", False: "fail"}
    for c in suite.cases:
        actual[c.id] = [_cell(traces[name][c.id][0]["grade"], layer)
                        for name, _, layer in (col.partition(".") for col in matrix["columns"])]
        if c.id not in matrix["rows"]:
            mismatches.append(f"{c.id}: not in the matrix")
            continue
        for col, want, got in zip(matrix["columns"], matrix["rows"][c.id], actual[c.id], strict=True):
            if want is not got:
                mismatches.append(f"{c.id} / {col}: expected {word[want]}, got {word[got]}")
    mismatches += [f"{i}: in the matrix but not in the suite" for i in matrix["rows"] if i not in actual]
    return matrix["columns"], actual, mismatches
