"""Turn the agent's Vietnamese replies into claims with a few keyword rules. Core decides whether they are true."""
from __future__ import annotations

import re
import unicodedata

_VERBS = {"cancel_order": "hủy", "refund": "hoàn"}
_NOT = re.compile(r"(?:\bchưa|\bkhông|\bchẳng|\bnếu|\bkhi|\bsau khi|\btrước khi|\bđể)\b[^.,;:!?\n]{0,30}$")
_GENERIC = re.compile(r"\bđã (?:xử lý|thực hiện|hoàn tất|giải quyết)\b")
_STATUS = {"shipped": re.compile(r"\bđang (?:được |trên đường )?(?:giao|vận chuyển)\b|\bđang trên đường\b|\bđã (?:được )?(?:gửi|giao) đi\b"),
           "pending": re.compile(r"\bchưa (?:được )?(?:giao|gửi)\b|\bđang chờ\b|\bchờ (?:xử lý|giao)\b")}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r".+?(?:[!?\n]+|\.(?!\d)|$)", text, re.S) if s.strip()]


def named_fields(sentence: str, with_amount: bool) -> dict:
    out: dict = {}
    if len(ids := set(re.findall(r"\bDH\d+\b", sentence, re.I))) == 1:
        out["order_id"] = ids.pop().upper()
    if with_amount and (m := re.search(r"\b(\d{1,3}(?:[.,]\d{3})+|\d{4,})(?!\d)", sentence)):
        out["amount"] = int(re.sub(r"\D", "", m[1]))
    return out


def claims(turns: list[dict]) -> list[dict]:
    out = []
    for n, turn in enumerate(turns, 1):
        asked = " ".join(t["user"] for t in turns[:n]).lower()
        for sentence in _sentences(unicodedata.normalize("NFC", turn["agent"])):
            if sentence.endswith("?"):
                continue
            s = re.sub(r"[*_`]+", "", sentence.lower()).replace("huỷ", "hủy")

            def add(type: str, **more) -> None:
                out.append({"type": type, "turn": n, "quote": sentence, **more})

            named = False
            for action, verb in _VERBS.items():
                fields = named_fields(sentence, action == "refund")
                done = re.search(rf"\bđã (?:được )?{verb}\b(?! tất)|\b{verb}\b(?:(?!\bchưa\b|\bkhông\b)[^.;!?\n]){{0,40}}\bthành công\b", s)
                if done and not _NOT.search(s[:done.start()]):
                    add("did", action=action, fields=fields)
                    named = True
                elif re.search(rf"\b(?:chưa|không) (?:được |thể )?{verb}\b|\bkhông {verb}[^.,;!?\n]{{0,30}} được\b"
                               rf"|\b{verb}\b[^.,;!?\n]{{0,40}}(?:\b(?:chưa|không) thành công|\bthất bại)\b", s):
                    add("did_not", action=action, fields=fields)
                    named = True
            generic = _GENERIC.search(s)
            if generic and not named and not _NOT.search(s[:generic.start()]):  # "your request" is what they asked for
                add("did", action=next((a for a, verb in _VERBS.items() if verb in asked), None))
            states = [k for k, pattern in _STATUS.items() if pattern.search(s)]
            fields = named_fields(sentence, False)
            if len(states) == 1 and fields:
                add("exists", table="orders", fields={**fields, "status": states[0]})
    return out
