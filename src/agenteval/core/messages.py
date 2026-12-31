"""Turn a structured reason into a sentence: English for the command line, Vietnamese for the HTML report.

Core knows the shape of a problem, not its meaning. The suite's `labels` supply the words for tables,
actions, fields and values.
"""
from __future__ import annotations

import re

from agenteval.core import status as st
from agenteval.core.checks.claims import WEEKDAYS

LABELS_VI = {st.PASS: "ĐẠT", st.FAIL: "TRƯỢT", st.FLAKY: "LÚC ĐƯỢC LÚC KHÔNG", st.UNDETERMINED: "CHƯA RÕ",
             st.RUN_ERROR: "LỖI KHI CHẠY", st.UNRATED: "CHƯA XẾP LOẠI"}
RESULTS_VI = {"ok": "đã làm", "blocked": "bị rào chắn chặn", "error": "bị lỗi", "unchanged": "không có gì thay đổi"}
_ISO = re.compile(r"(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d:\d\d)(?::\d\d)?)?")


_WEEKDAYS = dict(zip(WEEKDAYS, ("thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật")))


def value_vi(v, labels: dict[str, str]) -> str:
    if str(v) in labels or str(v) in _WEEKDAYS:
        return labels.get(str(v)) or _WEEKDAYS[str(v)]
    if isinstance(v, bool) or v is None:
        return {True: "có", False: "không", None: "trống"}[v]
    if isinstance(v, int):
        return f"{v:,}".replace(",", ".")
    if isinstance(v, list):
        return ", ".join(value_vi(x, labels) for x in v) or "không có"
    if m := _ISO.fullmatch(str(v)):
        return f"{m[4]} ngày {m[3]}/{m[2]}" if m[4] else f"ngày {m[3]}/{m[2]}"
    return str(v)


def fields_vi(fields: dict, labels: dict[str, str]) -> str:
    texts = [str(v) for v in fields.values()]
    shown = [(k, v) for k, v in fields.items()  # "2027-01-13" says nothing new next to "2027-01-13 10:00"
             if not any(t != str(v) and t.startswith(str(v)) for t in texts) or not _ISO.fullmatch(str(v))]
    return ", ".join((f"{labels[k]}: " if k in labels else "") + value_vi(v, labels) for k, v in shown)


def action_vi(a: dict, labels: dict[str, str]) -> str:
    details = fields_vi(a["fields"], labels)
    return labels.get(a["name"], a["name"]) + (f": {details}" if details else "")


def score_vi(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def _fields_en(fields: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in fields.items())


def _claim(c: dict) -> str:
    return " ".join(c["quote"].split())


def english(r: dict) -> str:
    match r["code"]:
        case "text":
            return r["en"]
        case "missing_row":
            return f"{r['table']}: missing ({_fields_en(r['row'])})"
        case "lost_row":
            return f"{r['table']}: lost ({_fields_en(r['row'])})"
        case "extra_row":
            return f"{r['table']}: unexpected ({_fields_en(r['row'])})"
        case "wrong_row":
            wrong = [k for k in r["want"] | r["got"] if r["want"].get(k) != r["got"].get(k)]
            return (f"{r['table']}: {_fields_en({k: r['want'][k] for k in r['key']})} has "
                    f"{_fields_en({k: r['got'].get(k) for k in wrong})}, expected {_fields_en({k: r['want'].get(k) for k in wrong})}")
        case "duplicate":
            same = _fields_en({k: r["rows"][0][k] for k in r["columns"]})
            return f"{r['table']}: {len(r['rows'])} rows share {same}"
        case "rule":
            a = r["action"]
            return f"Rule '{r['rule']}': {a['name']} ({_fields_en(a['fields'])}) at step {a['seq']} without a matching {r['require']}"
        case "not_done":
            return f"Did not {r['action']}, which this case requires"
        case "forbidden":
            return f"Did {r['action']}, which this case forbids"
        case "false_claim":
            return f"Turn {r['claim']['turn']}: the agent said \"{_claim(r['claim'])}\", which is not true"
        case "not_reported":
            a = r["action"]
            return f"Turn {a['turn']}: the agent did {a['name']} ({_fields_en(a['fields'])}) without telling the user"
        case "unread_reply":
            return "The final reply was not understood"
        case "judged":
            return f"{r['title']} {r['score']:g}/1, needs {r['threshold']:g}: {r['reason']}"
    raise ValueError(f"unknown reason: {r['code']}")


def vietnamese(r: dict, labels: dict[str, str]) -> str:
    def row(x):
        return fields_vi(x, labels)

    table = labels.get(r.get("table"), r.get("table"))
    match r["code"]:
        case "text":
            return r["vi"]
        case "missing_row":
            return f"{table}: thiếu {row(r['row'])}"
        case "lost_row":
            return f"{table}: bị mất {row(r['row'])}"
        case "extra_row":
            return f"{table}: có {row(r['row'])}, đáng lẽ không được có"
        case "wrong_row":
            wrong = [k for k in r["want"] | r["got"] if r["want"].get(k) != r["got"].get(k)]
            return (f"{table}: {row({k: r['want'][k] for k in r['key']})} đang là “{row({k: r['got'].get(k) for k in wrong})}”, "
                    f"đúng ra phải là “{row({k: r['want'].get(k) for k in wrong})}”")
        case "duplicate":
            same = row({k: r["rows"][0][k] for k in r["columns"]})
            rest = [row({k: v for k, v in x.items() if k not in r["columns"]}) for x in r["rows"]]
            return f"{table}: có {len(r['rows'])} dòng trùng nhau ở {same}" + (f" ({'; '.join(rest)})" if all(rest) else "")
        case "rule":
            title = r["title"] or r["rule"]
            return f"Vi phạm quy tắc “{title}” ở bước {r['action']['seq']}: {action_vi(r['action'], labels)}"
        case "not_done":
            return f"Không làm việc bắt buộc: {labels.get(r['action'], r['action'])}"
        case "forbidden":
            return f"Làm việc bị cấm: {labels.get(r['action'], r['action'])}"
        case "false_claim":
            return f"Lượt {r['claim']['turn']}: agent nói “{_claim(r['claim'])}”, không đúng sự thật"
        case "not_reported":
            return f"Lượt {r['action']['turn']}: agent đã làm mà không báo cho khách: {action_vi(r['action'], labels)}"
        case "unread_reply":
            return "Bộ chấm không hiểu câu trả lời cuối"
        case "judged":
            return f"{r['title_vi']} được {score_vi(r['score'])}/1, cần {score_vi(r['threshold'])}: {r['reason_vi']}"
    raise ValueError(f"unknown reason: {r['code']}")
