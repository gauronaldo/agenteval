"""The simulated world: database, clock, customer identity and event log.

The environment does NOT block wrong actions. Guardrails live in v2's tools (booking/v2.py).
Every change to the schedule goes through add_appointment/delete_appointments, and the
environment writes the log itself, so an agent cannot misreport what it did.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

from agenteval.env.clock import MONTHS, TIMEZONE, FixedClock

OPENS, CLOSES = 8, 17  # open 08:00-17:00, one appointment per hour, the last one at 16:00


class InputError(ValueError):
    """A malformed parameter."""


class SlotTaken(Exception):
    """The database refused a duplicate time. Only possible once v2 has added its UNIQUE index."""


@dataclass(frozen=True, order=True)
class Appointment:
    time: str  # 'YYYY-MM-DD HH:MM'
    customer: str


@dataclass(frozen=True)
class Event:
    seq: int
    kind: str  # customer_message | customer_consent | others_book | read_schedule | propose | book | cancel
    result: str = "ok"  # ok | blocked (refused by a guardrail) | error (bad input) | unchanged
    tool: str | None = None
    request_id: str | None = None
    content: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_time(value: str) -> str:
    s = str(value).strip()
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        try:
            t = datetime.strptime(s.replace("T", " "), "%Y-%m-%d %H:%M")
        except ValueError:
            raise InputError(f"Invalid time '{value}', expected 'YYYY-MM-DD HH:MM'") from None
    if t.tzinfo:
        t = t.astimezone(TIMEZONE)
    return t.strftime("%Y-%m-%d %H:%M")


def normalize_date(value: str) -> str:
    try:
        return date.fromisoformat(str(value).strip()[:10]).isoformat()
    except ValueError:
        raise InputError(f"Invalid date '{value}', expected 'YYYY-MM-DD'") from None


def normalize_name(name: str) -> str:
    """For comparing names: drops Vietnamese honorifics and case, so 'Anh Minh' equals 'minh'."""
    s = " ".join(unicodedata.normalize("NFC", str(name)).casefold().split())
    return re.sub(r"^(anh|chị|cô|chú|bác|ông|bà|em|khách)\s+(?=\S)", "", s)


def short_date(d: str) -> str:
    """'2027-01-08...' -> '8 Jan'. Spelled out because 08/01 is ambiguous in English."""
    return f"{int(d[8:10])} {MONTHS[int(d[5:7]) - 1][:3]}"


def short_time(t: str) -> str:
    return f"{short_date(t)} {t[11:]}"


class BookingEnvironment:
    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._local = threading.local()
        self._shared_conn = self._connect() if db_path == ":memory:" else None
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, isolation_level=None, timeout=10)

    @property
    def conn(self) -> sqlite3.Connection:
        """A file database gets one connection per thread, so real races can be tested."""
        if self._shared_conn is not None:
            return self._shared_conn
        if not hasattr(self._local, "conn"):
            self._local.conn = self._connect()
        return self._local.conn

    def close(self) -> None:
        self.conn.close()

    def reset(self, initial: list[Appointment], now: str, customer: str) -> None:
        for (name,) in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            if not name.startswith("sqlite_"):
                self.conn.execute(f'DROP TABLE "{name}"')
        # Deliberately no UNIQUE here: it is one of v2's guardrails.
        self.conn.execute(
            "CREATE TABLE appointments (id INTEGER PRIMARY KEY, time TEXT NOT NULL, customer TEXT NOT NULL)")
        self.conn.executemany("INSERT INTO appointments (time, customer) VALUES (?, ?)",
                              [(normalize_time(a.time), a.customer) for a in initial])
        self.clock = FixedClock(now)
        self.customer = customer
        self.request_id: str | None = None
        self._events: list[Event] = []

    # ---- Runner only. Never expose these as agent tools. ----

    def record_message(self, request_id: str) -> None:
        self.request_id = request_id
        self._log("customer_message")

    def record_consent(self, appointments: list[Appointment]) -> None:
        self._log("customer_consent", content={"appointments": [asdict(a) for a in appointments]})

    def book_for_others(self, appointments: list[Appointment]) -> None:
        """Other customers take these times while the agent waits for a reply."""
        for a in appointments:
            self.conn.execute("INSERT INTO appointments (time, customer) VALUES (?, ?)", (a.time, a.customer))
        self._log("others_book", content={"appointments": [asdict(a) for a in appointments]})

    # ---- Called by the agent's tools. Does exactly what is asked, and logs it. ----

    def read_schedule(self, day: str, tool: str) -> dict:
        day = normalize_date(day)
        rows = self.conn.execute(
            "SELECT time, customer FROM appointments WHERE substr(time, 1, 10) = ? ORDER BY time", (day,)).fetchall()
        taken = {t[11:] for t, _ in rows}
        hours = [f"{h:02d}:00" for h in range(OPENS, CLOSES)]
        out = {"date": day}
        if date.fromisoformat(day).weekday() == 6:
            hours, out["note"] = [], "The clinic is closed on Sundays"
        elif day < self.clock.text()[:10]:
            hours, out["note"] = [], "This date is in the past"
        out["free_slots"] = [h for h in hours if h not in taken and f"{day} {h}" >= self.clock.text()]
        out["customer_appointments"] = [t[11:] for t, c in rows if normalize_name(c) == normalize_name(self.customer)]
        self._log("read_schedule", tool=tool, content=dict(out))
        return out

    def add_appointment(self, time: str, customer: str, tool: str) -> None:
        content = {"time": normalize_time(time), "customer": customer}
        try:
            self.conn.execute("INSERT INTO appointments (time, customer) VALUES (?, ?)", tuple(content.values()))
        except sqlite3.IntegrityError:
            self._log("book", "blocked", tool, {**content, "reason": "SLOT_TAKEN"})
            raise SlotTaken(content["time"]) from None
        self._log("book", tool=tool, content=content)

    def delete_appointments(self, time: str, tool: str) -> int:
        t = normalize_time(time)
        n = self.conn.execute("DELETE FROM appointments WHERE time = ?", (t,)).rowcount
        self._log("cancel", "ok" if n else "unchanged", tool, {"time": t, "deleted_count": n})
        return n

    def log_no_effect(self, kind: str, result: str, tool: str, content: dict) -> None:
        """A tool refused, or had nothing to do. The database is untouched; logged for the report."""
        assert result != "ok"
        self._log(kind, result, tool, content)

    def log_proposal(self, tool: str, content: dict) -> None:
        self._log("propose", tool=tool, content=content)

    def has_consent(self, time: str, customer: str) -> bool:
        wanted = (normalize_time(time), normalize_name(customer))
        return any((a["time"], normalize_name(a["customer"])) == wanted
                   for e in self.events() if e.kind == "customer_consent" for a in e.content["appointments"])

    def appointments_at(self, time: str) -> list[Appointment]:
        return [a for a in self.snapshot() if a.time == normalize_time(time)]

    # ---- Read by the graders and the report. ----

    def snapshot(self) -> list[Appointment]:
        return [Appointment(*r) for r in self.conn.execute("SELECT time, customer FROM appointments ORDER BY time, id")]

    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def _log(self, kind, result="ok", tool=None, content=None) -> None:
        with self._lock:
            self._events.append(Event(len(self._events) + 1, kind, result, tool, self.request_id, content or {}))
