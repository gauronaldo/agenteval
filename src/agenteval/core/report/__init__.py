"""Render results as self-contained HTML files, in Vietnamese. All domain words come from the suite's labels."""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from agenteval.core import status as st
from agenteval.core.checks import reasons
from agenteval.core.checks.claims import quoted
from agenteval.core.messages import LABELS_VI, RESULTS_VI, action_vi, fields_vi, score_vi, vietnamese
from agenteval.core.judge import metrics
from agenteval.core.suite import Suite, row_key


class NothingToShow(ValueError):
    """The first batch has no false green to tell the story with."""


def _changes(trace: dict, table: str, key: list[str]) -> list[tuple[str, dict]]:
    """The final rows, each marked same, changed, new or others, plus the rows that disappeared."""
    start = [row_key(r) for r in trace["state_before"].get(table, [])]
    others = [row_key(r) for r in trace["state_external"].get(table, [])]
    rows = []
    for r in trace["state_after"].get(table, []):
        k = row_key(r)
        source = next(((s, n) for s, n in ((start, "same"), (others, "others")) if k in s), None)
        rows.append((source[1] if source else "new", r))
        if source:
            source[0].remove(k)
    gone = {row_key(r): r for r in trace["state_before"].get(table, []) + trace["state_external"].get(table, [])}
    lost = [gone[k] for k in start + others]
    for i, (kind, r) in enumerate(rows):  # the same key with other values is one changed row, not two
        old = next((x for x in lost if key and all(x.get(k) == r.get(k) for k in key)), None)
        if kind == "new" and old:
            rows[i] = ("changed", r)
            lost.remove(old)
    return sorted(rows + [("lost", r) for r in lost], key=lambda x: row_key(x[1]))


def _clashing(rows: list[dict], unique: list[list[str]]) -> list[bool]:
    return [any(sum(all(r.get(c) is not None and r.get(c) == x.get(c) for c in cols) for x in rows) > 1 for cols in unique) for r in rows]


def _render(template: str, path: Path, suite: dict, **values) -> Path:
    labels = suite["labels"]
    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(row=lambda r: fields_vi(r, labels), reason=lambda r: vietnamese(r, labels), quoted=quoted,
                       action=lambda a: action_vi(a, labels), label=lambda x: labels.get(x, x), reasons=reasons,
                       changes=_changes, clashing=_clashing, score=score_vi)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(env.get_template(template).render(
        LABELS=LABELS_VI, RESULTS=RESULTS_VI, suite=suite, specs={c["id"]: c for c in suite["cases"]}, **values),
        encoding="utf-8")
    return path


def write_report(results: dict, folder: Path) -> Path:
    return _render("report.html.j2", folder / "report.html", results["suite"], cases=results["cases"],
                   meta=results["meta"], summary=results["summary"], metrics=metrics(Suite.model_validate(results["suite"])))


def _timeline(trace: dict, labels: dict[str, str]) -> list[tuple[str, str]]:
    """The conversation with the actions that matter in between, as (css class, text)."""
    def short(a: dict) -> str:
        return action_vi({**a, "fields": {k: v for k, v in a["fields"].items() if not isinstance(v, (list, dict))}}, labels)

    out = []
    for n, turn in enumerate(trace["turns"], 1):
        actions = [a for a in trace["actions"] if a["turn"] == n]
        out += [("alert", f"Cùng lúc đó, người khác: {short(a)}") for a in actions if a["by"] == "others"]
        out.append(("customer", turn["user"]))
        for a in actions:
            if a["by"] == "agent" and a["status"] == "blocked":
                out.append(("blocked", f"Hệ thống chặn lại: {short(a)}"))
            elif a["by"] == "agent" and a["status"] == "ok":
                out.append(("action", short(a)))
        out.append(("agent", turn["agent"]))
    return out


def write_demo(before: dict, after: dict, path: Path) -> Path:
    """One page for people who do not know the project: the clearest false green, then the numbers."""
    after_cases = {c["id"]: c for c in after["cases"]}
    # Wrong data is easier to grasp than a skipped step, so it wins a tie. After that, the first case does.
    worst = max(before["cases"], key=lambda c: (c["stability"]["false_greens"],
                                                any(t["grade"]["false_green"] and not t["grade"]["state"]["passed"] for t in c["runs"])))
    if not worst["stability"]["false_greens"]:
        raise NothingToShow("The first batch has no false green to show")
    fixed = after_cases[worst["id"]]
    bad = next(t for t in worst["runs"] if t["grade"]["false_green"])
    good = next((t for t in fixed["runs"] if t["grade"]["status"] == st.PASS), fixed["runs"][0])
    suite = before["suite"]
    return _render("demo.html.j2", path, suite, before=before, after=after, story=worst, fixed=fixed,
                   sides=[(before, bad, _timeline(bad, suite["labels"])), (after, good, _timeline(good, suite["labels"]))],
                   rows=[(c, after_cases[c["id"]]) for c in before["cases"]])
