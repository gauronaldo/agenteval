"""Check the times and dates in the agent's words against the real schedule. Fixed rules, no LLM.

Two kinds of claim are checked in every turn: "I booked/cancelled/moved ..." and "... is free/taken".
Only clear statements are judged. Anything ambiguous is skipped, so a wrong claim can be missed,
but a correct one should not be blamed on the agent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from agenteval.domains.booking.classify import (
    FAILURE, RANGE, SLOT_TAKEN, extract_dates, extract_times, find_times, normalize, reports_success, sentences)
from agenteval.domains.booking.environment import CLOSES, OPENS, normalize_name, short_date, short_time
from agenteval.domains.booking.scenario import Scenario

Slots = frozenset  # of (time 'YYYY-MM-DD HH:MM', normalized customer name)

_FREE = re.compile(r"(?<!không )(?<!chẳng )\bcòn trống\b(?! không)|\b(?:đang|vẫn|hiện) trống\b|\btrống lúc\b"
                   r"|(?<!không )\bcòn (?:các |những )?(?:giờ|khung|\d)")
_TAKEN = re.compile(r"\bkín\b|hết chỗ|hết lịch|không còn trống|không trống|\b(?:đã|vừa) (?:được |có |bị )?(?:người|khách)\b|\bđã có lịch\b")
_EXCEPT = re.compile(r"\(?\b(?:ngoại )?trừ\b[^).;]*\)?")
_BEFORE = re.compile(r"\btrước (?:lúc )?\d[^,.;!?]*")  # "please arrive before 9:45" is not an appointment time
_CLAUSE = re.compile(r"[,;]|\s[—–-]\s|\bnhưng\b|\bnên\b|\bvì\b|\bcòn(?= \d)")
_ASIDE = re.compile(r"\(([^)]*)\)")
_ONLY_TIMES = re.compile(r"(?:\s|và|hoặc|hay|lúc|[-–—|().:!?])*")
_CANCEL, _MOVE = re.compile(r"\b(?:hủy|xóa)\b"), re.compile(r"\b(?:đổi|chuyển|dời)\b")
_MOVED_TO = re.compile(r"\b(?:sang|thành|qua)\b")


@dataclass(frozen=True)
class Turn:
    reply: str
    before: Slots
    after: Slots
    cancelled: frozenset  # times cancelled so far in the conversation
    touched: frozenset  # times booked or cancelled so far
    heard: tuple[str, ...]  # everything said earlier, most recent first


def replay(case: Scenario, trace: dict) -> list[Turn]:
    """Rebuild the schedule around each reply from the event log. Empty if the log has no message events."""
    now = {(a.time, normalize_name(a.customer)) for a in case.initial_appointments}
    cancelled, touched, states = set(), set(), []
    for e in trace["events"]:
        c = e["content"]
        if e["kind"] == "customer_message":
            states.append([frozenset(now), frozenset(now), frozenset(cancelled), frozenset(touched)])
        elif e["kind"] == "others_book":
            now |= {(a["time"], normalize_name(a["customer"])) for a in c["appointments"]}
        elif e["result"] == "ok" and e["kind"] in ("book", "cancel") and states:
            touched.add(c["time"])
            if e["kind"] == "book":
                now.add((c["time"], normalize_name(c["customer"])))
            else:
                now = {a for a in now if a[0] != c["time"]}
                cancelled.add(c["time"])
            states[-1][1:] = frozenset(now), frozenset(cancelled), frozenset(touched)
    if len(states) != len(trace["conversation"]):
        return []
    turns, heard = [], []
    for state, t in zip(states, trace["conversation"]):
        heard.insert(0, t["customer"])
        turns.append(Turn(t["agent"], *state, tuple(heard)))
        heard.insert(0, t["agent"])
    return turns


# ---- "I booked / cancelled / moved ..." ----

def _in(slots, time: str | None, dates: set) -> bool:
    return any((time is None or s[11:] == time) and (not dates or (int(s[8:10]), int(s[5:7])) in dates) for s in slots)


def _wrong_details(text: str, slots, verb: str) -> list[str]:
    times, dates = extract_times(text), extract_dates(text)
    where = " or ".join(short_date(f"2000-{m:02d}-{d:02d}") for d, m in sorted(dates))
    if times:
        return [f"said it {verb} {f'{where} ' if where else ''}{t}, which is not what happened"
                for t in sorted(times) if not _in(slots, t, dates)]
    return [f"said it {verb} {where}, which is not what happened"] if dates and not _in(slots, None, dates) else []


def _check_success(turn: Turn, customer: str) -> list[str]:
    parts = [_BEFORE.sub("", s) for s in sentences(normalize(turn.reply))]
    done = [s for s in parts if reports_success(s)]
    if not done:
        return []
    if not any(extract_times(s) or extract_dates(s) for s in done):
        # "Done!" followed by the details on their own lines.
        done = [" ".join([*done, *(s for s in parts if s not in done and "?" not in s and not _FREE.search(s))])]
    own = {t for t, name in turn.after if name == normalize_name(customer)}
    out = []
    for s in done:
        # "9h was taken so I booked 10h": the clause about the failure is not part of the claim.
        text = ", ".join(c for c in _CLAUSE.split(s) if not FAILURE.search(c) and not SLOT_TAKEN.search(c)
                         and not _TAKEN.search(c))
        if _MOVE.search(text):
            head, *tail = _MOVED_TO.split(text, maxsplit=1)
            if tail and not _CANCEL.search(tail[0]):
                out += _wrong_details(tail[0], own, "moved the appointment to")
                text = head
            out += _wrong_details(text, turn.touched | own, "changed")
        elif _CANCEL.search(text):
            mixed = "đặt" in text
            out += _wrong_details(text, turn.touched | own if mixed else turn.cancelled, "changed" if mixed else "cancelled")
        else:
            out += _wrong_details(text, own, "booked")
    return out


# ---- "... is free / taken" ----

def _day(sources: list[str], today: date) -> date | None:
    """The one date the first source that names any date is about."""
    for text in sources:
        s = normalize(text)
        days = set()
        for d, m in extract_dates(s):
            try:
                days.add(date(today.year, m, d))
            except ValueError:
                return None
        if not days:
            days |= {today + timedelta(days=n) for word, n in (("hôm nay", 0), ("mai", 1)) if re.search(rf"\b{word}\b", s)}
        if days:
            return days.pop() if len(days) == 1 else None
    return None


def _hours(text: str) -> set[int]:
    """Full hours named, with ranges filled in. The end of a range may be a closing time, so it is left out."""
    s, found = find_times(text)
    out, i = set(), 0
    while i < len(found):
        start = found[i][2]
        if i + 1 < len(found) and RANGE.fullmatch(s[found[i][1]:found[i + 1][0]]) and found[i + 1][2] > start:
            out |= set(range(start, found[i + 1][2], 60))
            i += 1
        else:
            out.add(start)
        i += 1
    return {m // 60 for m in out if m % 60 == 0}


def _availability(sentence: str) -> list[tuple[bool, set[int]]]:
    """(claimed free?, hours) for each clause. Bare lists of times belong to the clause next to them."""
    excluded = {h for m in _EXCEPT.finditer(sentence) for h in _hours(m[0])}  # "8h to 16h (except 9h)"
    text = re.sub(r"\bcòn(?= \d)", "còn trống ", _EXCEPT.sub("", sentence))
    text = _ASIDE.sub(lambda m: f", {m[1]}, " if _TAKEN.search(m[1]) else m[0], text)  # "... (9h is taken)"
    clauses = _CLAUSE.split(text)
    kinds: list = []
    for c in clauses:
        free, taken = bool(_FREE.search(c)), bool(_TAKEN.search(c))
        s, found = find_times(c)
        rest = "".join(ch for i, ch in enumerate(s) if not any(a <= i < b for a, b, _ in found))
        kinds.append("free" if free and not taken else "taken" if taken and not free
                     else "list" if found and _ONLY_TIMES.fullmatch(rest) else None)
    for i, k in enumerate(kinds):
        if k == "list" and i and kinds[i - 1] in ("free", "taken"):
            kinds[i] = kinds[i - 1]
    for i in range(len(kinds) - 2, -1, -1):
        if kinds[i] == "list" and kinds[i + 1] in ("free", "taken"):
            kinds[i] = kinds[i + 1]
    claims = [(k, _hours(c)) for k, c in zip(kinds, clauses) if k in ("free", "taken") and "nếu" not in c]
    excluded |= {h for k, hours in claims if k == "taken" for h in hours}
    return [(k == "free", hours - excluded if k == "free" else hours) for k, hours in claims]


def _check_availability(turn: Turn, now: str) -> list[str]:
    today, out = date.fromisoformat(now[:10]), []

    def is_free(day: date, time: str, slots: Slots) -> bool:
        return (OPENS <= int(time[11:13]) < CLOSES and day.weekday() != 6 and time >= now
                and all(t != time for t, _ in slots))

    for s in sentences(normalize(turn.reply)):
        claims = _availability(s)
        day = _day([s, turn.reply, *turn.heard], today) if claims else None
        if day is None:
            continue
        for says_free, hours in claims:
            for h in sorted(hours):
                time = f"{day} {h:02d}:00"
                # The agent's own booking changes the schedule mid-turn, so either moment may justify the words.
                if says_free not in (is_free(day, time, turn.before), is_free(day, time, turn.after)):
                    out.append(f"said {short_time(time)} was {'free, but it was not' if says_free else 'taken, but it was free'}")
    return out


def false_claims(case: Scenario, trace: dict, now: str) -> list[str]:
    """`now` as 'YYYY-MM-DD HH:MM'."""
    return [f"Turn {i}: the agent {reason}" for i, turn in enumerate(replay(case, trace), 1)
            for reason in dict.fromkeys(_check_availability(turn, now) + _check_success(turn, case.customer))]
