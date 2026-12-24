"""agenteval: run | report | demo | regrade | diff | gate | validate | sanity

Only parses arguments and prints. The work happens in agents.py, baselines/ and evalkit/.
"""
from __future__ import annotations

import sys
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, NoReturn, Optional

import typer
from dotenv import load_dotenv
from pydantic import ValidationError

from agenteval.agents import LLM_AGENTS, build_factory, resolve_model
from agenteval.baselines import BASELINES
from agenteval.baselines.sanity import check_matrix
from agenteval.env import FixedClock
from agenteval.errors import ConfigurationError
from agenteval.evalkit import results as res
from agenteval.evalkit.diff import NotComparable, check_gate, compare
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.report import NothingToShow, write_demo, write_report
from agenteval.evalkit.runner import run_all
from agenteval.evalkit.schema import CaseSet, load_cases

app = typer.Typer(help="Grade AI agents by what they did, not by what they said.",
                  no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
DEFAULT_CASES = Path("cases/booking.yaml")
AgentName = Enum("AgentName", {n: n for n in (*LLM_AGENTS, *BASELINES)}, type=str)
CasesOption = Annotated[Path, typer.Option("--cases", help="Case file (YAML)")]


def _fail(message: str) -> NoReturn:
    typer.secho(message, fg="red", err=True)
    raise typer.Exit(1)


def _load_cases(path: Path) -> CaseSet:
    try:
        return load_cases(path)
    except FileNotFoundError:
        _fail(f"Case file not found: {path}. Run from the project folder, or pass --cases.")
    except ValidationError as e:
        _fail(f"Invalid case file: {path}\n" + "\n".join(
            f"  {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))


def _load_results(path: Path) -> dict:
    try:
        return res.load(path)
    except FileNotFoundError:
        _fail(f"Results not found: {path}")


def _print_summary(results: dict) -> None:
    s, meta = results["summary"], results["meta"]
    typer.echo()
    for label, value in (("Old-style check (L0)", f"{s['L0_passed']}/{s['cases']} pass"),
                         ("AgentEval (L1 + L2)", f"{s['stable_pass']}/{s['cases']} pass every run"),
                         ("False greens", ", ".join(s["false_green_cases"]) or "none")):
        typer.echo(f"{label} {'.' * (26 - len(label))} {value}")
    typer.echo()
    for c in results["cases"]:
        l3 = c["L3"]
        if l3["rating"] == st.PASS:
            continue
        typer.secho(f"{st.LABELS[l3['rating']]:<8}", fg="red" if l3["rating"] == st.FAIL else "yellow", nl=False)
        reasons = []
        for t in c["runs"]:
            g = t["grade"]
            if g["status"] == st.FAIL:
                reasons += [f"{layer}: {r}" for layer in ("L1", "L2") for r in g[layer]["reasons"]]
            elif g["note"]:
                reasons.append(g["note"])
        typer.echo(f" {c['id']:<26} {l3['passed']}/{l3['n']}  " + "; ".join(list(dict.fromkeys(reasons))[:2]))
    if s["unrated"]:
        typer.secho(f"\n{s['unrated']} cases are unrated. Resolve them before using these numbers: read the trace, "
                    "add classifier patterns, then run 'agenteval regrade --rerun'.", fg="yellow")
    if meta["model"]:
        cost = "unknown price for this model" if meta["cost_usd"] is None else f"{meta['cost_usd']:.4f} USD"
        typer.echo(f"\nCost: {cost} ({meta['usage'].get('calls', 0)} LLM calls)")


def _save(results: dict, folder: Path) -> None:
    res.save(results, folder)
    typer.echo(f"\nReport: {write_report(results, folder)}")


@app.command()
def run(
    agent: Annotated[AgentName, typer.Option(help="Agent to evaluate")],
    runs: Annotated[int, typer.Option(min=1, help="Runs per case")] = 5,
    case: Annotated[Optional[list[str]], typer.Option(help="Only this case (repeatable)")] = None,
    model: Annotated[Optional[str], typer.Option(help="Defaults to AGENTEVAL_MODEL")] = None,
    effort: Annotated[Optional[str], typer.Option(help="low | medium | high | xhigh | max")] = None,
    parallel: Annotated[int, typer.Option(min=1, help="Runs in parallel")] = 4,
    out: Annotated[Optional[Path], typer.Option(help="Output folder")] = None,
    cases: CasesOption = DEFAULT_CASES,
):
    """Run an agent on the case set, grade it and write a report."""
    case_set, name = _load_cases(cases), agent.value
    if case:
        unknown = set(case) - {c.id for c in case_set.cases}
        if unknown:
            _fail(f"Unknown case: {', '.join(sorted(unknown))}")
        case_set = case_set.model_copy(update={"cases": [c for c in case_set.cases if c.id in case]})
    model, effort = resolve_model(name, model, effort)
    typer.echo(f"{len(case_set.cases)} cases × {runs} runs | agent: {name} | model: {model or 'none'} | "
               f"simulated time: {FixedClock(case_set.environment.now).describe()}")

    def progress(t: dict) -> None:
        if model:
            typer.echo(f"  {t['case_id']} run {t['run']}: {st.LABELS[t['grade']['status']]}")

    try:
        make_agent, config = build_factory(name, model, effort)
        traces = run_all(case_set, make_agent, runs, parallel, progress)
    except ConfigurationError as e:
        _fail(f"Stopped: {e}")
    results = res.summarize(case_set, res.make_meta(case_set, name, runs, model, effort, config), traces)
    _print_summary(results)
    _save(results, out or Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_{name}")


@app.command()
def report(folder: Path):
    """Write the HTML report again from saved results."""
    typer.echo(f"Report: {write_report(_load_results(folder), folder)}")


@app.command()
def demo(
    before: Path,
    after: Path,
    out: Annotated[Path, typer.Option(help="HTML file to write")] = Path("runs/demo.html"),
):
    """Write one page for newcomers: the clearest false green of BEFORE next to AFTER, then the numbers."""
    a, b = _load_results(before), _load_results(after)
    try:
        compare(a, b)  # refuses batches that used different case sets
        typer.echo(f"Demo page: {write_demo(a, b, out)}")
    except (NotComparable, NothingToShow) as e:
        _fail(str(e))


@app.command()
def regrade(
    folder: Path,
    rerun: Annotated[bool, typer.Option("--rerun", help="Also repeat runs that errored or were cut short")] = False,
):
    """Grade saved traces again. Calls no LLM unless --rerun is given."""
    results = res.regrade(_load_results(folder))
    pending, meta = res.count_incomplete(results), results["meta"]
    if pending and not rerun:
        typer.secho(f"{pending} runs need repeating. Add --rerun to do it.", fg="yellow")
    elif pending:
        try:
            make_agent, config = build_factory(meta["agent"], meta["model"], meta["effort"])
            if config != meta["agent_config"]:
                _fail("The agent's prompt or tools have changed since this batch. Run the whole batch again.")
            results = res.rerun_incomplete(results, make_agent)
        except ConfigurationError as e:
            _fail(f"Stopped: {e}")
    _print_summary(results)
    _save(results, folder)


@app.command()
def diff(before: Path, after: Path):
    """Compare two batches that used the same case set."""
    a, b = _load_results(before), _load_results(after)
    try:
        d = compare(a, b)
    except NotComparable as e:
        _fail(str(e))
    typer.echo(f"{a['meta']['agent']} → {b['meta']['agent']}: {a['summary']['stable_pass']} → "
               f"{b['summary']['stable_pass']} of {a['summary']['cases']} cases pass every run")
    for w in d["warnings"]:
        typer.secho(f"Warning: {w}", fg="yellow")
    for key, color in (("improved", "green"), ("regressed", "red"), ("unrated", "yellow"), ("unchanged", None)):
        typer.secho(f"\n{key.upper()} ({len(d[key])})", fg=color)
        for m in d[key]:
            x, y = m["before"], m["after"]
            typer.echo(f"  {m['id']:<26} {st.LABELS[x['rating']]} {x['passed']}/{x['n']} → "
                       f"{st.LABELS[y['rating']]} {y['passed']}/{y['n']}")


@app.command()
def gate(baseline: Path, current: Path):
    """CI gate: exits with 1 if a case that was stable now fails at least 2/3 of its runs."""
    try:
        blockers, warnings = check_gate(_load_results(baseline), _load_results(current))
    except NotComparable as e:
        _fail(str(e))
    for w in warnings:
        typer.secho(f"WARNING  {w}", fg="yellow")
    for b in blockers:
        typer.secho(f"BLOCKED  {b}", fg="red")
    if blockers:
        raise typer.Exit(1)
    typer.secho("No regressions.", fg="green")


@app.command()
def validate(cases: CasesOption = DEFAULT_CASES):
    """Check the structure of the case file."""
    case_set = _load_cases(cases)
    typer.echo(f"Valid: {len(case_set.cases)} cases, fingerprint {case_set.fingerprint()}")


@app.command()
def sanity(cases: CasesOption = DEFAULT_CASES):
    """Run the three baselines and compare every cell with the expected matrix."""
    columns, actual, mismatches = check_matrix(_load_cases(cases))
    typer.echo(f"{'':<26} " + " ".join(f"{c:<12}" for c in columns))
    for case_id, row in actual.items():
        typer.echo(f"{case_id:<26} " + " ".join(f"{'✓' if x else '✗':<12}" for x in row))
    if mismatches:
        _fail("\nDoes not match the matrix:\n" + "\n".join(f"  {m}" for m in mismatches))
    typer.secho(f"\nAll {sum(map(len, actual.values()))} cells match.", fg="green")


def main() -> None:
    for s in (sys.stdout, sys.stderr):  # Windows consoles default to an encoding without ✓ or Vietnamese
        s.reconfigure(encoding="utf-8")
    load_dotenv(Path.cwd() / ".env")
    app()


if __name__ == "__main__":
    main()
