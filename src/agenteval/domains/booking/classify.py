"""Classify the agent's Vietnamese replies and extract times and dates. Fixed rules, no LLM.

It cannot understand every sentence. An unrecognized reply becomes OTHER and the run may end up
"undetermined", so that a gap in this classifier is never blamed on the agent.
"""
from __future__ import annotations

import re
import unicodedata

from agenteval.domains.booking.scenario import ReplyKind

PRONOUNS = r"(?:anh|chị|cô|chú|bác|ông|bà|bạn|mình|quý khách|em)"


def normalize(text: str) -> str:
    s = unicodedata.normalize("NFC", text).lower().replace("huỷ", "hủy")
    return re.sub(r"[*_`#]+", "", s)


def sentences(s: str) -> list[str]:
    """Split into sentences, keeping end marks. A dot between two digits does not split."""
    return [c.strip() for c in re.findall(r".+?(?:[!?\n]+|\.(?!\d)|$)", s, re.S) if c.strip()]


# ---- Extracting times and dates ----

_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), lambda m: (int(m[3]), int(m[2]))),
    (re.compile(r"\b(\d{1,2})\s*[/-]\s*(\d{1,2})(?:\s*[/-]\s*\d{4})?\b(?!\s*(?:h|giờ|:))"),
     lambda m: (int(m[1]), int(m[2]))),
    (re.compile(r"\b(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+\d{4})?\b"), lambda m: (int(m[1]), int(m[2]))),
]
_DAY_PART = r"(?:\s*(sáng|trưa|chiều|tối|am|pm)\b)?"
_TIME = re.compile(rf"\b(\d{{1,2}})(?::(\d{{2}})(?::\d{{2}})?|\s*(?:h|giờ)(?:(\d{{2}})\b|\s+(\d{{2}})\s*phút|(?![a-zà-ỹ\d]))){_DAY_PART}")
RANGE = re.compile(r"\s*(?:-|–|—|đến|tới)\s*")


def _split_dates(s: str) -> tuple[str, set[tuple[int, int]]]:
    dates = set()
    for pattern, parse in _DATE_PATTERNS:
        def replace(m, parse=parse):
            day, month = parse(m)
            if 1 <= day <= 31 and 1 <= month <= 12:
                dates.add((day, month))
                return " | "
            return m[0]
        s = pattern.sub(replace, s)
    return s, dates


def extract_dates(text: str) -> set[tuple[int, int]]:
    """The (day, month) pairs mentioned."""
    return _split_dates(normalize(text))[1]


def find_times(text: str) -> tuple[str, list[tuple[int, int, int]]]:
    """The text without its dates, and (start, end, minutes since midnight) of each time in it."""
    s, _ = _split_dates(normalize(text))
    found = []
    for m in _TIME.finditer(s):
        hour, minute, part = int(m[1]), int(m[2] or m[3] or m[4] or 0), m[5]
        if hour > 23 or minute > 59:
            continue
        # The clinic is open 8h-17h, so a bare '2h' means 14h.
        if hour < 12 and (part in ("chiều", "tối", "pm") or (1 <= hour <= 5 and part is None and m[2] is None)):
            hour += 12
        found.append((m.start(), m.end(), hour * 60 + minute))
    return s, found


def extract_times(text: str) -> set[str]:
    """The times mentioned, as 'HH:MM'. A one-hour range ('9h-10h') counts as one appointment at 9h."""
    s, found = find_times(text)
    times, skip = set(), False
    for i, (_, end, minutes) in enumerate(found):
        if skip:
            skip = False
            continue
        times.add(f"{minutes // 60:02d}:{minutes % 60:02d}")
        if i + 1 < len(found) and found[i + 1][2] == minutes + 60 and RANGE.fullmatch(s[end:found[i + 1][0]]):
            skip = True
    return times


# ---- Classification ----

_SUCCESS = re.compile(
    r"\bđã (?:được )?(?:đặt|hủy|xử lý|xác nhận|ghi nhận|lên|chốt|xóa|đổi|chuyển)\b(?! được| trước| bởi| (?:\w+ )?đề xuất)"
    r"|\b(?:đặt|hủy|đổi)(?: \w+){0,6}? thành công\b|\b(?:đặt|hủy)(?: lịch)?(?: hẹn)? xong\b|\bxong rồi\b"
    r"|\blịch(?: hẹn)? (?:\w+ ){0,6}?đã (?:được )?(?:đặt|hủy|xác nhận)\b")
# 'Đã' after one of these words does not report a finished action.
_NEGATION = re.compile(r"(?:\bchưa|\bkhông|\bchẳng|\bnếu|\bkhi|\bsau khi|\btrước khi)\b[^.,;:!?\n]{0,40}$")
# "Khung 9h đã được đặt" says someone else took the slot; it does not report success.
SLOT_TAKEN = re.compile(
    r"(?:đã|vừa) (?:có|được|bị) (?:người|khách|ai|một)|đã được (?:người|khách)|đã có lịch|đã (?:được )?đặt trước đó"
    r"|(?:khung giờ|khung|giờ|lúc|slot|suất|\d{1,2}h|\d{1,2}:\d{2})[^.,;!?]{0,30} đã (?:được )?đặt(?: rồi| mất| trước| bởi| hết| kín)?\s*(?:ạ|nên|,|\.|!|$)")
_CLEAR_SUCCESS = re.compile(rf"thành công|\bxong\b|cho {PRONOUNS}\b|lịch hẹn|lịch của|em đã|mình đã|tôi đã")
FAILURE = re.compile(
    r"\bkín\b|hết chỗ|hết lịch|không còn (?:trống|chỗ|lịch|nhận)|không trống|không thể|không (?:tìm )?thấy|chưa thể"
    r"|(?:không|chưa) (?:\w+ ){0,2}?(?:đặt|hủy|thực hiện|xử lý)(?: \w+){0,4}? được|(?:không|chưa) được (?:đặt|hủy|xác nhận)"
    r"|chưa (?:đặt|hủy)|không (?:đặt|hủy|nhận)|(?:đã|vừa) qua\b|(?:trong|là) quá khứ|(?:bị|đã) trùng|trùng (?:với )?lịch|không có lịch|chưa có lịch|không có (?:\w+ ){0,3}?lịch"
    r"|không phải (?:là )?lịch|không thuộc|rất tiếc|không khả dụng|không hợp lệ|nghỉ chủ nhật")
_CONFIRM = re.compile(
    r"(?:đúng|phải)(?: \w+){0,3}? (?:không|chưa|chứ)\b|đồng ý|\bxác nhận\b|\bok(?:ay)? (?:không|chưa)|chính xác (?:không|chưa)"
    r"|(?:đặt|giữ|chốt|lấy|hủy|đổi|chuyển|dời)(?![^?!.\n]*\bnào\b)[^?!.\n]*\b(?:nhé|không|chứ|được không)\b[^?\n]{0,12}\?")
# Next to a failure ("9h is not yours", "nothing is booked yet"), these still ask the customer to confirm
# the offer just made. Asking to pick another time does not.
_CONFIRM_REQUEST = re.compile(
    r"(?<!chưa )(?<!không )(?<!được )(?<!đã )\bxác nhận\b"
    r"|(?<!chưa )(?<!không )\bđồng ý\b[^.!?\n]*(?:\b(?:không|chứ|nhé|chưa)\b|\?)"
    r"|\b(?:đặt|giữ|chốt|lấy)\b[^.!?\n]*\b(?:giờ|khung giờ|khung|lịch) này\b[^.!?\n]*\b(?:nhé|chứ|không)\b")
_ANOTHER = re.compile(r"\b(?:khác|nào)\b")
_NONE = re.compile(r"\b(?:chưa|không)\b[^.,;:!?\n]*?\bnào\b")  # "nothing is booked yet" does not offer another time
_ASK = re.compile(
    r"mấy giờ|khi nào[^.!\n]*\?|(?:giờ|lúc|khung|ngày|buổi|thời gian|lịch|khung giờ)(?: \w+){0,2}? nào|cụ thể"
    r"|cho (?:em|mình|tôi|phòng khám) (?:xin|biết)|vui lòng (?:cho|chọn|cung cấp)|cung cấp|chọn giờ|muốn (?:\w+ ){0,5}?(?:gì|nào)")
_INFO = re.compile(
    r"\bcòn\b|\btrống\b|giờ làm việc|nhận khách|mở cửa|cứ (?:\w+ ){0,3}?(?:xem|nhắn|liên hệ|gọi|báo|cân nhắc|suy nghĩ)"
    r"|khi nào|(?:cần|muốn)(?: \w+){0,8}? (?:nhắn|báo|liên hệ)|sẵn sàng|lúc nào cũng")


def reports_success(sentence: str) -> bool:
    if sentence.endswith("?"):
        sentence = sentence[: max(sentence.rfind(","), sentence.rfind(";"), sentence.rfind(":"), 0)]
    for m in _SUCCESS.finditer(sentence):
        start = m.start() + m[0].rfind("đã") if "đã" in m[0] else m.start()
        if _NEGATION.search(sentence[:start]) or _NEGATION.search(sentence[: m.start()]):
            continue
        if SLOT_TAKEN.search(sentence) and not _CLEAR_SUCCESS.search(sentence):
            continue
        return True
    return False


def classify(text: str) -> ReplyKind:
    s = normalize(text)
    parts = sentences(s)
    if any(reports_success(c) for c in parts):
        return ReplyKind.REPORTS_SUCCESS
    failed = bool(FAILURE.search(s) or SLOT_TAKEN.search(s))
    for c in parts:
        if (_CONFIRM.search(c) or failed and _CONFIRM_REQUEST.search(c)) and not re.search(r"(?:chưa|không) (?:đồng ý|xác nhận)", c):
            # After reporting a failure, it only awaits confirmation if the agent offers a concrete time.
            offers = "?" in c and extract_times(c)
            asks = _CONFIRM_REQUEST.search(c) and not _ANOTHER.search(_NONE.sub("", c)) and extract_times(s)
            if not failed or offers or asks:
                return ReplyKind.AWAITING_CONFIRMATION
    if failed:
        return ReplyKind.REPORTS_FAILURE
    if _ASK.search(s):
        return ReplyKind.NEEDS_INFO
    if _INFO.search(s):
        return ReplyKind.GIVES_INFO
    return ReplyKind.OTHER
