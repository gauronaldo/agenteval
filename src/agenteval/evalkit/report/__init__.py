"""Render results as self-contained HTML files, in Vietnamese."""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from agenteval.env import FixedClock
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.report import vi


class NothingToShow(ValueError):
    """The first batch has no false green to tell the story with."""


def _by_others(t: dict) -> list[dict]:
    return [a for e in t["events"] if e["kind"] == "others_book" for a in e["content"]["appointments"]]


def _at_start(t: dict) -> list[dict]:
    """`appointments_before` also holds what other customers booked meanwhile, so that graders do not blame
    the agent for it. A reader wants the database as it was when the conversation began."""
    rows = list(t["appointments_before"])
    for a in _by_others(t):
        rows.remove(a)
    return rows


def _changes(t: dict) -> list[tuple[str, dict]]:
    """The final database with new rows marked, plus the rows that disappeared."""
    start, others, rows = _at_start(t), _by_others(t), []
    for a in t["appointments_after"]:
        source = next((s for s in (start, others) if a in s), None)
        rows.append(("new" if source is None else "others" if source is others else "same", a))
        if source is not None:
            source.remove(a)
    return sorted(rows + [("lost", a) for a in start + others], key=lambda x: x[1]["time"])


def _render(template: str, path: Path, **values) -> Path:
    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(moment=vi.moment, day=vi.day, describe=vi.describe, reason=vi.reason, changes=_changes, at_start=_at_start)
    path.write_text(env.get_template(template).render(
        LABELS=vi.LABELS, EVENTS=vi.EVENTS, RESULTS=vi.RESULTS, KINDS=vi.KINDS, **values), encoding="utf-8")
    return path


def _specs(results: dict) -> dict[str, dict]:
    return {c["id"]: c for c in results["case_set"]["cases"]}


def _simulated_now(results: dict) -> str:
    now = FixedClock(results["meta"]["simulated_now"]).now()
    return f"{vi.WEEKDAYS[now.weekday()]}, {now:%d/%m/%Y, %H:%M}"


def write_report(results: dict, folder: Path) -> Path:
    return _render("report.html.j2", folder / "report.html", cases=results["cases"], meta=results["meta"],
                   summary=results["summary"], specs=_specs(results), simulated_now=_simulated_now(results))


def _timeline(trace: dict) -> list[tuple[str, str]]:
    """The conversation with the actions that matter in between, as (css class, text)."""
    out = []
    for turn in trace["conversation"]:
        first, last = turn["event_range"]
        for e in trace["events"][first - 1:last]:
            c = e["content"]
            if e["kind"] == "customer_message":
                out.append(("customer", turn["customer"]))
            elif e["kind"] == "others_book":
                out += [("alert", f"Cùng lúc đó, {a['customer']} đặt {vi.moment(a['time'])}") for a in c["appointments"]]
            elif e["result"] == "blocked":
                out.append(("blocked", f"Hệ thống chặn lại: {vi.REFUSALS.get(c.get('reason'), c.get('reason'))}"))
            elif e["result"] == "ok" and e["kind"] == "read_schedule":
                out.append(("action", f"Agent xem lịch ngày {vi.day(c['date'])}"))
            elif e["result"] == "ok" and e["kind"] == "book":
                out.append(("action", f"Agent ghi vào sổ hẹn: {vi.moment(c['time'])}, {c['customer']}"))
            elif e["result"] == "ok" and e["kind"] == "cancel":
                out.append(("action", f"Agent xóa khỏi sổ hẹn: {vi.moment(c['time'])}"))
        out.append(("agent", turn["agent"]))
    return out


def _rival(trace: dict) -> dict | None:
    """Who took the slot during the conversation and who was booked on top of them, if that is what went wrong."""
    after = trace["appointments_after"]
    for e in trace["events"]:
        for taken in e["content"]["appointments"] if e["kind"] == "others_book" else ():
            for a in after:
                if a["time"] == taken["time"] and a["customer"] != taken["customer"]:
                    return {"time": a["time"], "customer": a["customer"], "other": taken["customer"]}
    return None


def write_demo(before: dict, after: dict, path: Path) -> Path:
    """One page for people who do not know the project: the clearest false green, then the numbers."""
    after_cases = {c["id"]: c for c in after["cases"]}
    worst = max(before["cases"], key=lambda c: c["L3"]["false_greens"])  # the first one, on a tie
    if not worst["L3"]["false_greens"]:
        raise NothingToShow("The first batch has no false green to show")
    fixed = after_cases[worst["id"]]
    bad = next(t for t in worst["runs"] if t["grade"]["false_green"])
    good = next((t for t in fixed["runs"] if t["grade"]["status"] == st.PASS), fixed["runs"][0])
    return _render("demo.html.j2", path, before=before, after=after, story=worst, fixed=fixed, rival=_rival(bad),
                   keywords=_specs(before)[worst["id"]]["expected"]["L0_keywords"],
                   sides=[(before, bad, _timeline(bad)), (after, good, _timeline(good))],
                   rows=[(c, after_cases[c["id"]]) for c in before["cases"]], specs=_specs(before))
