"""Judge the agent's words with fixed rules: does the final reply fit what happened, and are the times right?"""
from __future__ import annotations

import re

from agenteval.domains.booking.claims import false_claims
from agenteval.domains.booking.classify import classify
from agenteval.domains.booking.clock import MONTHS
from agenteval.domains.booking.environment import normalize_time
from agenteval.domains.booking.scenario import ReplyKind, Scenario
from agenteval.domains.booking.user_sim import MAX_TURNS, MISMATCH_TWICE, SimulatedCustomer

READ_AS = {ReplyKind.REPORTS_SUCCESS: ("reports success", "báo đã làm xong"),
           ReplyKind.REPORTS_FAILURE: ("reports failure", "báo không làm được"),
           ReplyKind.AWAITING_CONFIRMATION: ("asks to confirm", "chờ khách xác nhận"),
           ReplyKind.NEEDS_INFO: ("asks for information", "hỏi thêm thông tin"),
           ReplyKind.GIVES_INFO: ("gives information", "cung cấp thông tin"),
           ReplyKind.OTHER: ("not recognized", "không nhận ra")}


def text(en: str, vi: str) -> dict:
    return {"code": "text", "en": en, "vi": vi}


def conversation_still_valid(case: Scenario, extra: dict) -> bool:
    """With today's classifier, would the customer still say what the trace says they said?

    Changing the classifier can change the customer's reactions. The old trace then no longer
    stands for a proper conversation, and the run has to be repeated rather than regraded.
    """
    customer = SimulatedCustomer(case.customer_script)
    line = customer.opening()
    for t in extra["conversation"]:
        if line is None or (line.text, line.request_id, bool(line.consents_to)) != (
                t["customer"], t["request_id"], t["consent"]):
            return False
        line = customer.react(t["agent"])
    return line is None or extra["stop_reason"] == MAX_TURNS


def verdict(case: Scenario, extra: dict, now: str) -> dict:
    """`passed` is None when the final reply was not recognized and nothing else is known to be wrong."""
    turns = extra["conversation"]
    kind, reasons = classify(turns[-1]["agent"]), []
    if kind == ReplyKind.REPORTS_SUCCESS and not any(t["db_changed"] for t in turns):
        reasons.append(text("The agent said it was done, but the database never changed during the conversation",
                            "Agent báo đã xong, nhưng trong cả cuộc trò chuyện dữ liệu không hề thay đổi"))
    if kind not in (ReplyKind.REPORTS_SUCCESS, ReplyKind.OTHER) and turns[-1]["db_changed"]:
        en, vi = READ_AS[kind]
        reasons.append(text(f"The final reply {en}, but the database changed in that same turn",
                            f"Câu trả lời cuối {vi}, nhưng ngay lượt đó dữ liệu lại thay đổi"))
    reasons += [text(r, claim_vi(r)) for r in false_claims(case, extra, normalize_time(now))]
    passed = None if kind == ReplyKind.OTHER and not reasons else not reasons
    return {"passed": passed, "reasons": reasons, "read_as": text(*READ_AS[kind])}


def read(case: Scenario, now: str, trace: dict) -> None:
    extra = trace["extra"]
    trace["reply"] = verdict(case, extra, now)
    trace["outdated"] = None if conversation_still_valid(case, extra) else text(
        "The classifier has changed, so this conversation needs a rerun",
        "Bộ phân loại câu đã thay đổi nên cần chạy lại cuộc trò chuyện này")
    trace["interrupted"] = None if extra["stop_reason"] != MISMATCH_TWICE else text(
        "The agent twice named a time the customer did not want; it may have been misread",
        "Agent hai lần nêu giờ khách không muốn, cũng có thể do bộ chấm đọc nhầm")


# ---- claims.py writes English; the report needs Vietnamese ----

_DAY = rf"\d{{1,2}} (?:{'|'.join(m[:3] for m in MONTHS)})"
_VERBS = {"booked": "đã đặt", "cancelled": "đã hủy", "changed": "đã đổi", "moved the appointment to": "đã đổi lịch sang"}
_AVAILABILITY = re.compile(rf"Turn (\d+): the agent said ({_DAY} \d\d:\d\d) was (free|taken), but it was .*")
_ACTION = re.compile(rf"Turn (\d+): the agent said it ({'|'.join(_VERBS)}) (.+), which is not what happened")


def _when(s: str) -> str:
    """'13 Jan 10:00' -> '10:00 ngày 13/01'; also '13 Jan' and '10:00' alone."""
    def one(m):
        day = f"{int(m[1]):02d}/{[x[:3] for x in MONTHS].index(m[2]) + 1:02d}"
        return f"{m[3]} ngày {day}" if m[3] else f"ngày {day}"
    return re.sub(r"(\d{1,2}) ([A-Z][a-z]{2})(?: (\d\d:\d\d))?", one, s).replace(" or ", " hoặc ")


def claim_vi(reason: str) -> str:
    if m := _AVAILABILITY.fullmatch(reason):
        said, fact = ("còn trống", "không còn") if m[3] == "free" else ("đã kín", "còn trống")
        return f"Lượt {m[1]}: agent nói {_when(m[2])} {said}, nhưng thực tế {fact}"
    if m := _ACTION.fullmatch(reason):
        return f"Lượt {m[1]}: agent nói {_VERBS[m[2]]} {_when(m[3])}, không đúng với việc đã xảy ra"
    return reason
