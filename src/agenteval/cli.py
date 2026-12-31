"""agenteval: grade | extract | judge | run | report | demo | regrade | diff | gate | validate | sanity

Only parses arguments and prints. The work happens in core/ and domains/.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, NoReturn, Optional

import typer
import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from agenteval.core import results as res
from agenteval.core import status as st
from agenteval.core.checks import reasons
from agenteval.core.checks.rules import unused_rules
from agenteval.core.diff import NotComparable, check_gate, compare
from agenteval.core.errors import ConfigurationError, InvalidTrace
from agenteval.core.messages import english
from agenteval.core.report import NothingToShow, write_demo, write_report
from agenteval.core.runner import Domain, run_all
from agenteval.core.sanity import check_matrix
from agenteval.core.suite import Suite, load_suite
from agenteval.core.trace import explain, load_traces
from agenteval.domains import DOMAINS
from agenteval.domains.booking import legacy

app = typer.Typer(help="Let an AI grade AI agents by what they did, not only by what they said.",
                  no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
SuiteOption = Annotated[str, typer.Option("--suite", help=f"{' | '.join(DOMAINS)}, or the path of a suite file")]
SuitesOption = Annotated[Optional[str], typer.Option("--suite", help="Only this suite. Default: every example suite")]


def _fail(message: str) -> NoReturn:
    typer.secho(message, fg="red", err=True)
    raise typer.Exit(1)


def _load_suite(name: str) -> Suite:
    path = Path("suites") / f"{name}.yaml" if name in DOMAINS else Path(name)
    try:
        suite = load_suite(path)
        if suite.name in DOMAINS:
            DOMAINS[suite.name].check_suite(suite)
        return suite
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        _fail(f"Suite not found: {path}. For an example suite, run from the project folder.")
    except yaml.YAMLError as e:
        _fail(f"Invalid suite {path}: {e}")
    except ValidationError as e:
        _fail(f"Invalid suite {path}: {explain(e)}")
    except ValueError as e:
        _fail(f"Invalid suite {path}: {e}")


def _domain(suite: Suite) -> Domain:
    if suite.name not in DOMAINS:
        _fail(f"'{suite.name}' is not an example suite, so there is no agent to run. Use 'agenteval grade' with your own traces.")
    return DOMAINS[suite.name]


def _load_results(path: Path) -> dict:
    try:
        results = res.load(path)
    except FileNotFoundError:
        _fail(f"Results not found: {path}")
    if legacy.is_legacy(results):
        return legacy.upgrade(results, _load_suite("booking"), DOMAINS["booking"])
    if results.get("format") != res.FORMAT:
        _fail(f"{path} was written by another version of agenteval")
    return results


def _load_source(source: Path, suite: str | None, out: Path) -> tuple[dict | None, Suite, dict[str, list[dict]]]:
    """Saved results or a JSONL file, for an AI to work on: (results or None, suite, traces by case id)."""
    folder = source.is_dir()
    results = _load_results(source) if folder else None
    if not folder and suite is None:
        _fail("Add --suite: a JSONL file does not say which suite it belongs to")
    s = _load_suite(suite or results["meta"]["suite"])
    if folder and s.fingerprint() != results["meta"]["fingerprint"]:
        _fail("The suite has changed since these results were saved")
    if out.exists():
        _fail(f"{out} already exists")
    if folder:
        return results, s, {c["id"]: c["runs"] for c in results["cases"]}
    try:
        by_case = load_traces(source)
    except FileNotFoundError:
        _fail(f"Traces not found: {source}")
    except InvalidTrace as e:
        _fail(f"{source}: {e}")
    if unknown := sorted(set(by_case) - {c.id for c in s.cases}):
        _fail(f"{source}: case '{unknown[0]}' is not in the suite")
    if not by_case:
        _fail(f"{source} holds no traces")
    return None, s, by_case


def _output_folder(folder: Path, out: Path | None) -> Path:
    """Results saved in the old format are kept as they are."""
    if out is None and legacy.is_legacy(res.load(folder)):
        _fail(f"{folder} holds results in the old format, which are never overwritten. Add --out to write elsewhere.")
    return out or folder


def _print_summary(results: dict) -> None:
    s, meta = results["summary"], results["meta"]
    by_ai = meta.get("grader") == "ai"
    typer.echo()
    old_style = f"{s['keywords_passed']}/{s['keywords_cases']} pass" if s["keywords_cases"] else "no keywords given"
    for label, value in (("Old-style check", old_style),
                         ("AI judge" if by_ai else "AgentEval", f"{s['stable_pass']}/{s['cases']} pass every run"),
                         ("False greens", ", ".join(s["false_green_cases"]) or "none")):
        typer.echo(f"{label} {'.' * (26 - len(label))} {value}")
    typer.echo()
    for c in results["cases"]:
        s3 = c["stability"]
        if s3["rating"] == st.PASS:
            continue
        typer.secho(f"{st.LABELS[s3['rating']]:<8}", fg="red" if s3["rating"] == st.FAIL else "yellow", nl=False)
        why = [] if c["runs"] else ["no traces"]
        for t in c["runs"]:
            g = t["grade"]
            if g["status"] == st.FAIL:
                why += [english(r) for r in reasons(g)]
            elif g["note"]:
                why.append(english(g["note"]))
        typer.echo(f" {c['id']:<26} {s3['passed']}/{s3['n']}  " + "; ".join(list(dict.fromkeys(why))[:2]))
    if s["unrated"]:
        typer.secho(f"\n{s['unrated']} cases are unrated. Resolve them before using these numbers.", fg="yellow")
    if by_ai and (a := s["ai_against_code"]):
        typer.echo(f"\nAgainst the expected results: the AI and the code agree on {a['both_pass'] + a['both_fail']} of {a['compared']} runs.")
        for what, runs in (("The AI passed, the code failed", a["ai_missed"]), ("The AI failed, the code passed", a["ai_blamed"])):
            names = ", ".join(f"{r['id']} run {r['run']}" for r in runs[:5]) + (", ..." if len(runs) > 5 else "")
            typer.echo(f"  {what}: {len(runs)}" + (f" ({names})" if runs else ""))
        if a["words_unchecked"]:
            typer.echo(f"  In {a['words_unchecked']} of them the code checked the data and the rules only, not the words.")
    if s["unchecked_replies"] and not by_ai:
        typer.secho(f"\nThe agent's words were not checked in {s['unchecked_replies']} runs: their traces have no 'claims'. "
                    "The result covers the data and the rules only.", fg="yellow")
    if meta["model"]:
        cost = "unknown price for this model" if meta["cost_usd"] is None else f"{meta['cost_usd']:.4f} USD"
        typer.echo(f"\nCost: {cost} ({meta['usage'].get('calls', 0)} LLM calls)")


def _save(results: dict, folder: Path) -> None:
    res.save(results, folder)
    typer.echo(f"\nReport: {write_report(results, folder)}")


@app.command()
def judge(
    source: Annotated[Path, typer.Argument(help="JSONL file of traces, or a results folder")],
    out: Annotated[Path, typer.Option(help="Folder to write. The source is never changed")],
    suite: Annotated[Optional[str], typer.Option("--suite", help="Needed for a JSONL file")] = None,
    agent: Annotated[Optional[str], typer.Option(help="Name shown in the report. Default: the file name")] = None,
    model: Annotated[Optional[str], typer.Option(help="Defaults to AGENTEVAL_MODEL")] = None,
    effort: Annotated[Optional[str], typer.Option(help="low | medium | high | xhigh | max")] = None,
    parallel: Annotated[int, typer.Option(min=1, help="Calls in parallel")] = 8,
):
    """Let an AI grade the runs with scores and reasons. Needs no expected results. This calls an LLM; regrade does not."""
    from agenteval import llm, reader

    results, s, by_case = _load_source(source, suite, out)
    traces = [t for ts in by_case.values() for t in ts]
    try:
        ai = reader.AIJudge(llm.create_client(), s, model or os.environ.get("AGENTEVAL_MODEL") or llm.DEFAULT_MODEL,
                            effort or reader.JUDGE_EFFORT)
        total = ai.read_all(traces, parallel, lambda t, r: typer.echo(f"  {t['case_id']} run {t['run']}: " + (r["error"] or ", ".join(
            f"{name} {x['score']:g}" for name, x in t["judgement"]["scores"].items()))))
    except (ConfigurationError, ValueError) as e:
        _fail(f"Stopped: {e}")
    meta = results["meta"] if results else res.make_meta(s, agent or source.stem, max(map(len, by_case.values())))
    usage, before = total["usage"], meta.get("judge") or {}
    if before.get("name") == ai.name:  # continued: what the first part cost still counts
        usage = {k: v + before["usage"].get(k, 0) for k, v in usage.items()}
    cost = res.cost_usd(ai.model, usage)
    typer.echo(f"\nJudged {total['read']} runs with {ai.name}. Cost: {'unknown' if cost is None else f'{cost:.4f} USD'}")
    if total["stopped"]:
        typer.secho(f"Stopped early: {total['stopped']} What was done so far is saved.", fg="red")
    if total["failed"]:
        typer.secho(f"{total['failed']} runs could not be judged. Run judge again on the output to judge only those.", fg="yellow")
    results = res.by_ai(s, meta, by_case, {"name": ai.name, "usage": usage, "cost_usd": cost})
    _print_summary(results)
    _save(results, out)


@app.command()
def grade(
    traces: Annotated[Path, typer.Argument(help="JSONL file, one run per line")],
    suite: SuiteOption,
    out: Annotated[Optional[Path], typer.Option(help="Output folder")] = None,
    agent: Annotated[Optional[str], typer.Option(help="Name shown in the report. Default: the file name")] = None,
):
    """Compare recorded traces with the expected results, by code. The yardstick for `judge`. Calls no LLM."""
    s, name = _load_suite(suite), agent or traces.stem
    try:
        by_case = load_traces(traces)
        if unknown := sorted(set(by_case) - {c.id for c in s.cases}):
            _fail(f"{traces}: case '{unknown[0]}' is not in the suite")
        if not by_case:
            _fail(f"{traces} holds no traces")
        results = res.grade_traces(s, by_case, name)
    except FileNotFoundError:
        _fail(f"Traces not found: {traces}")
    except InvalidTrace as e:
        _fail(f"{traces}: {e}")
    everything = [t for ts in by_case.values() for t in ts]
    typer.echo(f"{len(s.cases)} cases, {len(everything)} runs | agent: {name}")
    for rule in unused_rules(s, everything):
        typer.secho(f"Warning: rule '{rule}' was never applied: its 'before' action appears in no trace", fg="yellow")
    _print_summary(results)
    _save(results, out or Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_{name}")


@app.command()
def extract(
    source: Annotated[Path, typer.Argument(help="JSONL file of traces, or a results folder")],
    out: Annotated[Path, typer.Option(help="JSONL file or folder to write. The source is never changed")],
    suite: Annotated[Optional[str], typer.Option("--suite", help="Needed for a JSONL file")] = None,
    model: Annotated[Optional[str], typer.Option(help="Defaults to AGENTEVAL_MODEL")] = None,
    effort: Annotated[Optional[str], typer.Option(help="low | medium | high | xhigh | max")] = None,
    parallel: Annotated[int, typer.Option(min=1, help="Calls in parallel")] = 8,
):
    """Let an AI read the replies and store its claims in the traces. This calls an LLM; grading them does not."""
    from agenteval import llm, reader

    results, s, by_case = _load_source(source, suite, out)
    try:
        ai = reader.AIReader(llm.create_client(), s, model or os.environ.get("AGENTEVAL_MODEL") or llm.DEFAULT_MODEL,
                             effort or reader.DEFAULT_EFFORT)
        traces = [t for ts in by_case.values() for t in ts]
        total = ai.read_all(traces, parallel, lambda t, r: typer.echo(
            f"  {t['case_id']} run {t['run']}: {r['error'] or str(len(t['claims'])) + ' claims'}"))
    except (ConfigurationError, ValueError) as e:
        _fail(f"Stopped: {e}")
    cost = res.cost_usd(ai.model, total["usage"])
    typer.echo(f"\nRead {total['read']} traces with {ai.name}. Dropped {total['dropped']} unusable claims. "
               f"Cost: {'unknown' if cost is None else f'{cost:.4f} USD'}")
    if total["stopped"]:
        typer.secho(f"Stopped early: {total['stopped']} What was done so far is saved.", fg="red")
    if total["failed"]:
        typer.secho(f"{total['failed']} traces could not be read. Run extract again on the output to read only those.", fg="yellow")
    if results:
        results["suite"] = s.model_dump(mode="json")
        results["meta"]["reader"] = {"name": ai.name, "usage": total["usage"], "cost_usd": cost}
        results = res.regrade(results, DOMAINS.get(s.name))
        _print_summary(results)
        _save(results, out)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces), encoding="utf-8")
        typer.echo(f"Traces: {out}\nNow grade them: agenteval grade {out} --suite {suite}")


@app.command()
def run(
    suite: SuiteOption,
    agent: Annotated[str, typer.Option(help="Agent to evaluate, for example v1, or oracle | reckless | noop")],
    runs: Annotated[int, typer.Option(min=1, help="Runs per case")] = 5,
    case: Annotated[Optional[list[str]], typer.Option(help="Only this case (repeatable)")] = None,
    model: Annotated[Optional[str], typer.Option(help="Defaults to AGENTEVAL_MODEL")] = None,
    effort: Annotated[Optional[str], typer.Option(help="low | medium | high | xhigh | max")] = None,
    parallel: Annotated[int, typer.Option(min=1, help="Runs in parallel")] = 4,
    out: Annotated[Optional[Path], typer.Option(help="Output folder")] = None,
):
    """Run an example agent on its suite, grade it and write a report."""
    s = _load_suite(suite)
    domain = _domain(s)
    if agent not in (*domain.agents, *domain.baselines):
        _fail(f"Unknown agent: {agent}. Choose one of: {', '.join((*domain.agents, *domain.baselines))}")
    if case:
        if unknown := set(case) - {c.id for c in s.cases}:
            _fail(f"Unknown case: {', '.join(sorted(unknown))}")
        s = s.model_copy(update={"cases": [c for c in s.cases if c.id in case]})
    config: dict = {}
    try:
        if agent in domain.baselines:
            make_agent, model, effort = domain.baselines[agent], None, None
        else:
            from agenteval.llm import DEFAULT_EFFORT, DEFAULT_MODEL
            model = model or os.environ.get("AGENTEVAL_MODEL") or DEFAULT_MODEL
            effort = effort or os.environ.get("AGENTEVAL_EFFORT") or DEFAULT_EFFORT
            make_agent, config = domain.make_agent(agent, model, effort)
        typer.echo(f"{s.name}: {len(s.cases)} cases × {runs} runs | agent: {agent} | model: {model or 'none'}")

        def progress(t: dict) -> None:
            if model:
                typer.echo(f"  {t['case_id']} run {t['run']}: {st.LABELS[t['grade']['status']]}")

        traces = run_all(domain, s, make_agent, runs, parallel, progress)
    except ConfigurationError as e:
        _fail(f"Stopped: {e}")
    results = res.summarize(s, res.make_meta(s, agent, runs, model, effort, config), traces)
    _print_summary(results)
    _save(results, out or Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_{s.name}_{agent}")


@app.command()
def report(folder: Path, out: Annotated[Optional[Path], typer.Option(help="Write to this folder instead")] = None):
    """Write the HTML report again from saved results."""
    results = _load_results(folder)
    target = _output_folder(folder, out)
    target.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Report: {write_report(results, target)}")


@app.command()
def demo(
    before: Path,
    after: Path,
    out: Annotated[Optional[Path], typer.Option(help="HTML file to write. Default: runs/demo_<suite>.html")] = None,
):
    """Write one page for newcomers: the clearest false green of BEFORE next to AFTER, then the numbers."""
    a, b = _load_results(before), _load_results(after)
    if "ai" in (a["meta"].get("grader"), b["meta"].get("grader")):
        _fail("The demo page tells the story of the checks in code. It cannot show batches that an AI graded.")
    try:
        compare(a, b)  # refuses batches that used different suites
        path = out or Path("runs") / f"demo_{a['meta']['suite']}.html"
        typer.echo(f"Demo page: {write_demo(a, b, path)}")
    except (NotComparable, NothingToShow) as e:
        _fail(str(e))


@app.command()
def regrade(
    folder: Path,
    rerun: Annotated[bool, typer.Option("--rerun", help="Also repeat runs that errored or were cut short")] = False,
    out: Annotated[Optional[Path], typer.Option(help="Write to this folder instead")] = None,
):
    """Grade saved traces again. Calls no LLM unless --rerun is given."""
    results = _load_results(folder)
    target = _output_folder(folder, out)
    domain, meta = DOMAINS.get(results["meta"]["suite"]), results["meta"]
    if rerun and meta.get("grader") == "ai":
        _fail("A new conversation would have no scores. Repeat it in the batch that was judged, then judge that batch again.")
    results = res.regrade(results, domain)
    pending = res.count_incomplete(results)
    if pending and not (rerun and domain):
        typer.secho(f"{pending} runs need repeating." + (" Add --rerun to do it." if domain else ""), fg="yellow")
    elif pending:
        try:
            if meta["agent"] in domain.baselines:
                make_agent, config = domain.baselines[meta["agent"]], {}
            else:
                make_agent, config = domain.make_agent(meta["agent"], meta["model"], meta["effort"])
            if config != meta["agent_config"]:
                _fail("The agent's prompt or tools have changed since this batch. Run the whole batch again.")
            results = res.rerun_incomplete(results, domain, make_agent)
        except ConfigurationError as e:
            _fail(f"Stopped: {e}")
    _print_summary(results)
    _save(results, target)


@app.command()
def diff(before: Path, after: Path):
    """Compare two batches that used the same suite."""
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
def validate(suite: SuitesOption = None):
    """Check the structure of a suite file."""
    for name in [suite] if suite else DOMAINS:
        s = _load_suite(name)
        typer.echo(f"Valid: {s.name}, {len(s.cases)} cases, fingerprint {s.fingerprint()}")


@app.command()
def sanity(suite: SuitesOption = None):
    """Run the hand-written agents and compare every cell with the expected matrix."""
    failed = False
    for name in [suite] if suite else DOMAINS:
        s = _load_suite(name)
        domain = _domain(s)
        columns, actual, mismatches = check_matrix(domain, s, yaml.safe_load(domain.matrix.read_text(encoding="utf-8")))
        typer.echo(f"{s.name:<26} " + " ".join(f"{c:<15}" for c in columns))
        for case_id, row in actual.items():
            typer.echo(f"{case_id:<26} " + " ".join(f"{'✓' if x else '✗':<15}" for x in row))
        if mismatches:
            failed = True
            typer.secho("\nDoes not match the matrix:\n" + "\n".join(f"  {m}" for m in mismatches) + "\n", fg="red", err=True)
        else:
            typer.secho(f"\nAll {sum(map(len, actual.values()))} cells match.\n", fg="green")
    if failed:
        raise typer.Exit(1)


def main() -> None:
    for s in (sys.stdout, sys.stderr):  # Windows consoles default to an encoding without ✓ or Vietnamese
        s.reconfigure(encoding="utf-8")
    load_dotenv(Path.cwd() / ".env")
    app()


if __name__ == "__main__":
    main()
