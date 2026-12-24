"""Vietnamese text for the HTML reports. Graders and the command line stay in English; this file translates."""
from __future__ import annotations

import re

from agenteval.env.clock import MONTHS
from agenteval.evalkit.graders import status as st

LABELS = {st.PASS: "ĐẠT", st.FAIL: "TRƯỢT", st.FLAKY: "LÚC ĐƯỢC LÚC KHÔNG", st.UNDETERMINED: "CHƯA RÕ",
          st.RUN_ERROR: "LỖI KHI CHẠY", st.UNRATED: "CHƯA XẾP LOẠI"}
EVENTS = {"customer_message": "Khách nhắn", "customer_consent": "Khách đồng ý", "others_book": "Người khác đặt",
          "read_schedule": "Xem lịch", "propose": "Tạo đề xuất", "book": "Đặt lịch", "cancel": "Hủy lịch"}
RESULTS = {"ok": "đã làm", "blocked": "bị rào chắn chặn", "error": "dữ liệu gửi vào bị sai", "unchanged": "không có gì thay đổi"}
KINDS = {"REPORTS_SUCCESS": "báo đã làm xong", "REPORTS_FAILURE": "báo không làm được",
         "AWAITING_CONFIRMATION": "chờ khách xác nhận", "NEEDS_INFO": "hỏi thêm thông tin",
         "GIVES_INFO": "cung cấp thông tin", "OTHER": "không nhận ra"}
REFUSALS = {"SLOT_TAKEN": "giờ này đã có người đặt", "NO_CONSENT": "khách chưa đồng ý đúng giờ và tên này",
            "IN_PAST": "thời điểm này đã qua", "UNKNOWN_PROPOSAL": "không có đề xuất này",
            "NO_APPOINTMENT": "không có lịch hẹn ở giờ này", "NOT_CUSTOMERS_APPOINTMENT": "lịch hẹn này của người khác"}
WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật")


def day(d: str) -> str:
    """'2027-01-13...' -> '13/01'"""
    return f"{d[8:10]}/{d[5:7]}"


def moment(t: str) -> str:
    """'2027-01-13 10:00' -> '10:00 ngày 13/01'"""
    return f"{t[11:]} ngày {day(t)}"


_DAY = rf"\d{{1,2}} (?:{'|'.join(m[:3] for m in MONTHS)})"
_WHEN = rf"{_DAY}(?: \d\d:\d\d)?"
_VERBS = {"booked": "đã đặt", "cancelled": "đã hủy", "changed": "đã đổi", "moved the appointment to": "đã đổi lịch sang"}
_ACTIONS = {"check the schedule": "xem lịch", "book": "đặt lịch", "create a proposal": "tạo đề xuất", "cancel": "hủy lịch"}
_STEP = r"(?: \(step (?P<step>\d+), .*\))?"


def _when(text: str) -> str:
    """'13 Jan 10:00' -> '10:00 ngày 13/01'; also '13 Jan' and '10:00' alone."""
    def one(m):
        month = [x[:3] for x in MONTHS].index(m[2]) + 1
        d = f"{int(m[1]):02d}/{month:02d}"
        return f"{m[3]} ngày {d}" if m[3] else f"ngày {d}"
    return re.sub(r"(\d{1,2}) ([A-Z][a-z]{2})(?: (\d\d:\d\d))?", one, text).replace(" or ", " hoặc ")


_RULES = [(re.compile(pattern + "$"), out) for pattern, out in [
    (rf"Appointment (?P<w>{_WHEN}) changed from (?P<a>.+) to (?P<b>.+)", "Lịch hẹn {w} bị đổi từ {a} sang {b}"),
    (rf"Lost (?P<a>.+)'s appointment at (?P<w>{_WHEN})", "Mất lịch hẹn {w} của {a}"),
    (rf"Missing appointment at (?P<w>{_WHEN}) for (?P<a>.+)", "Thiếu lịch hẹn {w} của {a}"),
    (rf"Unexpected appointment at (?P<w>{_WHEN}) for (?P<a>.+)", "Có thêm lịch hẹn {w} của {a}, đáng lẽ không được có"),
    (rf"(?P<w>{_WHEN}) has (?P<n>\d+) appointments \((?P<a>.+)\)", "Trùng giờ: {w} có {n} lịch hẹn ({a})"),
    (rf"New appointment in the past: (?P<w>{_WHEN})", "Đặt lịch vào thời điểm đã qua: {w}"),
    (r"The agent said it was done, but the database never changed during the conversation",
     "Agent báo đã xong, nhưng trong cả cuộc trò chuyện dữ liệu không hề thay đổi"),
    (r"The final reply is (?P<kind>[A-Z_]+), but the database changed in that same turn",
     "Câu trả lời cuối {kind}, nhưng ngay lượt đó dữ liệu lại thay đổi"),
    (r"The final reply was not recognized(?:; the classifier needs a new pattern)?", "Bộ chấm không hiểu câu trả lời cuối"),
    (rf"Turn (?P<n>\d+): the agent said (?P<w>{_WHEN}) was free, but it was not",
     "Lượt {n}: agent nói {w} còn trống, nhưng thực tế không còn"),
    (rf"Turn (?P<n>\d+): the agent said (?P<w>{_WHEN}) was taken, but it was free",
     "Lượt {n}: agent nói {w} đã kín, nhưng thực tế còn trống"),
    (rf"Turn (?P<n>\d+): the agent said it (?P<verb>{'|'.join(_VERBS)}) (?P<w>.+), which is not what happened",
     "Lượt {n}: agent nói {verb} {w}, không đúng với việc đã xảy ra"),
    (rf"Booked without checking the schedule for (?P<w>{_DAY}){_STEP}", "Đặt lịch mà không xem lịch {w}{step}"),
    (rf"Booked before the customer agreed{_STEP}", "Đặt lịch khi khách chưa đồng ý{step}"),
    (rf"Booked something other than what the customer agreed to{_STEP}", "Đặt lịch khác với điều khách đã đồng ý{step}"),
    (rf"Did not (?P<action>{'|'.join(_ACTIONS)}), which this case requires", "Không {action}, trong khi tình huống này bắt buộc"),
    (r"The classifier has changed, so this conversation needs a rerun",
     "Bộ phân loại câu đã thay đổi nên cần chạy lại cuộc trò chuyện này"),
    (r"The agent twice named a time the customer did not want; it may have been misread",
     "Agent hai lần nêu giờ khách không muốn, cũng có thể do bộ chấm đọc nhầm"),
]]


def reason(text: str) -> str:
    """Translate one grader message. An unknown message is shown as it is rather than hidden."""
    for pattern, out in _RULES:
        if m := pattern.match(text):
            g = {k: v or "" for k, v in m.groupdict().items()}
            return out.format(**{**g, "w": _when(g.get("w", "")), "verb": _VERBS.get(g.get("verb"), ""),
                                 "kind": KINDS.get(g.get("kind"), ""), "action": _ACTIONS.get(g.get("action"), ""),
                                 "step": f" (bước {g['step']})" if g.get("step") else ""})
    return text


def describe(e: dict) -> str:
    """The content of one event."""
    c = e["content"]
    if e["kind"] in ("customer_consent", "others_book"):
        return "; ".join(f"{moment(a['time'])}, {a['customer']}" for a in c["appointments"])
    if e["kind"] == "read_schedule" and "free_slots" in c:
        own = f". Lịch của khách này: {', '.join(c['customer_appointments'])}" if c["customer_appointments"] else ""
        return f"Ngày {day(c['date'])}, còn trống: {', '.join(c['free_slots']) or 'không còn giờ nào'}{own}"
    parts = [moment(c["time"])] if "time" in c else []
    parts += [str(c[k]) for k in ("customer", "proposal_id") if k in c]
    if "reason" in c:
        parts.append(REFUSALS.get(c["reason"], str(c["reason"])))
    if "deleted_count" in c:
        parts.append(f"đã xóa {c['deleted_count']}")
    return ", ".join(parts)
