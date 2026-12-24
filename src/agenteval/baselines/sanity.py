"""Run the three baselines and compare every cell with the expected matrix."""
from pathlib import Path

import yaml

from agenteval.baselines import BASELINES
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.runner import run_all
from agenteval.evalkit.schema import CaseSet


def _cell(grade: dict, layer: str) -> bool:
    if not layer:  # the oracle column: every layer must pass
        return grade["status"] == st.PASS and grade["L1"]["passed"] and grade["L2"]["passed"]
    return (grade["L1"][layer] if layer.startswith("L1") else grade[layer])["passed"]


def check_matrix(case_set: CaseSet) -> tuple[list[str], dict[str, list[bool]], list[str]]:
    """Return (column names, actual results, mismatches)."""
    matrix = yaml.safe_load((Path(__file__).parent / "matrix.yaml").read_text(encoding="utf-8"))
    traces = {name: run_all(case_set, agent, runs=1) for name, agent in BASELINES.items()}
    actual, mismatches = {}, []
    word = {True: "pass", False: "fail"}
    for c in case_set.cases:
        actual[c.id] = [_cell(traces[name][c.id][0]["grade"], layer)
                        for name, _, layer in (col.partition(".") for col in matrix["columns"])]
        if c.id not in matrix["rows"]:
            mismatches.append(f"{c.id}: not in the matrix")
            continue
        for col, want, got in zip(matrix["columns"], matrix["rows"][c.id], actual[c.id], strict=True):
            if want is not got:
                mismatches.append(f"{c.id} / {col}: expected {word[want]}, got {word[bool(got)]}")
    mismatches += [f"{i}: in the matrix but not in the case set" for i in matrix["rows"] if i not in actual]
    return matrix["columns"], actual, mismatches
