"""Render results as one self-contained HTML file."""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from agenteval.env import FixedClock, short_date, short_time
from agenteval.evalkit.graders import status as st

EVENTS = {"customer_message": "Customer message", "customer_consent": "Customer agreed",
          "others_book": "Someone else books", "read_schedule": "Check schedule",
          "propose": "Create proposal", "book": "Book", "cancel": "Cancel"}
RESULTS = {"ok": "done", "blocked": "blocked by guardrail", "error": "bad input", "unchanged": "nothing changed"}
KINDS = {"REPORTS_SUCCESS": "reports success", "REPORTS_FAILURE": "reports it could not be done",
         "AWAITING_CONFIRMATION": "awaiting confirmation", "NEEDS_INFO": "asks for information",
         "GIVES_INFO": "gives information", "OTHER": "not recognized"}


def _describe(e: dict) -> str:
    c = e["content"]
    if e["kind"] in ("customer_consent", "others_book"):
        return "; ".join(f"{short_time(a['time'])}, {a['customer']}" for a in c["appointments"])
    if e["kind"] == "read_schedule" and "free_slots" in c:
        own = f". Customer's own: {', '.join(c['customer_appointments'])}" if c["customer_appointments"] else ""
        return f"{short_date(c['date'])}, free: {', '.join(c['free_slots']) or 'none'}{own}"
    parts = [short_time(c["time"])] if "time" in c else []
    parts += [str(c[k]) for k in ("customer", "proposal_id", "reason") if k in c]
    if "deleted_count" in c:
        parts.append(f"deleted {c['deleted_count']}")
    return ", ".join(parts)


def _changes(t: dict) -> list[tuple[str, dict]]:
    """The final database with new rows marked, plus the rows that disappeared."""
    left, rows = list(t["appointments_before"]), []
    for a in t["appointments_after"]:
        rows.append(("same" if a in left else "new", a))
        if a in left:
            left.remove(a)
    return sorted(rows + [("lost", a) for a in left], key=lambda x: x[1]["time"])


def write_report(results: dict, folder: Path) -> Path:
    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(short_time=short_time, describe=_describe, changes=_changes)
    html = env.get_template("report.html.j2").render(
        cases=results["cases"], meta=results["meta"], summary=results["summary"],
        LABELS=st.LABELS, EVENTS=EVENTS, RESULTS=RESULTS, KINDS=KINDS,
        specs={c["id"]: c for c in results["case_set"]["cases"]},
        simulated_now=FixedClock(results["meta"]["simulated_now"]).describe())
    path = folder / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
