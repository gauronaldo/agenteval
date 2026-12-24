"""Is the final data exactly what it should be?"""
from __future__ import annotations

from collections import Counter

from agenteval.core.errors import InvalidTrace
from agenteval.core.suite import Case, Suite, duplicates, row_key


def _count(rows: list[dict]) -> Counter:
    return Counter(row_key(r) for r in rows)


def _pairs(missing: Counter, extra: Counter, key: list[str], rows: dict[str, dict]):
    """Rows that are there but with other values than expected. Takes them out of both counters."""
    for m in sorted(missing.elements()):
        want = rows[m]
        for x in sorted(extra.elements()):
            got = rows[x]
            if all(k in want and want[k] == got.get(k) for k in key):
                missing[m] -= 1
                extra[x] -= 1
                yield want, got
                break


def check_state(suite: Suite, case: Case, trace: dict) -> dict:
    """`wrongdoing` is separate from `passed`: a new row that is merely missing may only mean that the
    conversation stopped too early, but a lost, changed or extra row is the agent's doing."""
    unknown = (set(trace["state_before"]) | set(trace["state_after"]) | set(trace["state_external"])) - set(suite.state)
    if unknown:
        raise InvalidTrace(f"table '{sorted(unknown)[0]}' is not declared under 'state' in the suite")
    reasons, wrongdoing = [], False
    for name, table in suite.state.items():
        if name not in trace["state_before"] or name not in trace["state_after"]:
            raise InvalidTrace(f"table '{name}' is missing from state_before or state_after")
        before = _count(trace["state_before"][name] + trace["state_external"].get(name, []))
        after = _count(trace["state_after"][name])
        want = _count(case.expected.final_state[name]) if name in case.expected.final_state else before
        missing, extra = want - after, after - want
        rows = {row_key(r): r for r in (*case.expected.final_state.get(name, []), *trace["state_external"].get(name, []),
                                        *trace["state_before"][name], *trace["state_after"][name])}
        wrongdoing |= bool(extra) or any(before[k] for k in missing)
        if table.key:
            reasons += [{"code": "wrong_row", "table": name, "key": table.key, "want": w, "got": g}
                        for w, g in _pairs(missing, extra, table.key, rows)]
        reasons += [{"code": "lost_row" if before[k] else "missing_row", "table": name, "row": rows[k]}
                    for k in sorted(missing.elements())]
        reasons += [{"code": "extra_row", "table": name, "row": rows[k]} for k in sorted(extra.elements())]
        for columns in table.unique:
            for same in duplicates(trace["state_after"][name], columns):
                reasons.append({"code": "duplicate", "table": name, "columns": columns, "rows": same})
                wrongdoing = True
    return {"passed": not reasons, "reasons": reasons, "wrongdoing": wrongdoing}
