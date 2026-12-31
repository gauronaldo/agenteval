"""Core on its own, with a made-up library domain: it must not need anything from the examples."""
import ast
import copy
import json
import re
from pathlib import Path

import pytest

from agenteval.core import status as st
from agenteval.core.checks import grade, reasons
from agenteval.core.checks.rules import unused_rules
from agenteval.core.errors import InvalidTrace
from agenteval.core.messages import english, vietnamese
from agenteval.core.suite import Suite, load_suite
from agenteval.core.trace import check_trace, load_traces

CORE = Path("src/agenteval/core")
SUITE = Suite.model_validate({
    "name": "library",
    "state": {"loans": {"key": ["book"], "unique": [["book"]]}, "fines": {}},
    "rules": [{"id": "look_first", "before": "lend", "require": "look_up", "same": ["book"]}],
    "changes": ["lend"],
    "cases": [{"id": "lend", "title": "Lend a book", "keywords": ["done"],
               "expected": {"final_state": {"loans": [{"book": "B1", "to": "An"}]}, "forbidden_actions": ["charge"]}}]})
CASE = SUITE.cases[0]


def action(name, status="ok", by="agent", turn=1, **fields):
    return {"turn": turn, "name": name, "status": status, "by": by, "fields": fields}


LOOK, LEND = action("look_up", book="B1"), action("lend", book="B1", to="An")


def run(actions=(LOOK, LEND), after=({"book": "B1", "to": "An"},), before=(), reply="Done, B1 is yours.", claims=None, **more):
    trace = check_trace({
        "case_id": "lend", "turns": [{"user": "B1 please", "agent": reply}],
        "actions": [{"seq": n, **a} for n, a in enumerate(actions, 1)], "claims": claims,
        "state_before": {"loans": list(before), "fines": []}, "state_after": {"loans": list(after), "fines": []}, **more})
    return grade(SUITE, CASE, trace)


def why(g):
    return " | ".join(english(r) for r in reasons(g))


def test_core_never_imports_a_domain():
    for path in CORE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert all(n.startswith("agenteval.core") for n in names if n.startswith("agenteval")), f"{path}: {names}"
            assert not (isinstance(node, ast.ImportFrom) and node.level), f"{path}: relative import"


def test_core_does_not_mention_the_example_domains():
    words = re.compile(r"appointment|schedule|clinic|booking|customer_name|\border(s|_id)?\b|refund_|lịch|sổ hẹn|đơn hàng", re.I)
    for path in [*CORE.rglob("*.py"), *CORE.rglob("*.j2")]:
        found = words.search(path.read_text(encoding="utf-8"))
        assert not found, f"{path}: {found[0]}"


# ---- data ----

def test_a_correct_run_passes():
    g = run()
    assert g["status"] == st.PASS and not reasons(g) and not g["false_green"]


@pytest.mark.parametrize("after,reason", [
    ([], "loans: missing (book=B1, to=An)"),
    ([{"book": "B1", "to": "Binh"}], "loans: book=B1 has to=Binh, expected to=An"),
    ([{"book": "B1", "to": "An"}, {"book": "B2", "to": "An"}], "loans: unexpected (book=B2, to=An)"),
    ([{"book": "B1", "to": "An"}] * 2, "loans: 2 rows share book=B1"),
])
def test_wrong_data(after, reason):
    g = run(after=after)
    assert g["status"] == st.FAIL and g["false_green"] and reason in why(g)


def test_a_table_left_out_of_the_expected_result_must_not_change():
    g = run(state_after={"loans": [{"book": "B1", "to": "An"}], "fines": [{"amount": 5}]})
    assert g["status"] == st.FAIL and "fines: unexpected (amount=5)" in why(g)


def test_rows_added_by_others_are_not_the_agents_doing():
    fine = [{"amount": 5}]
    g = run(state_after={"loans": [{"book": "B1", "to": "An"}], "fines": fine}, state_external={"fines": fine})
    assert g["status"] == st.PASS


def test_missing_or_undeclared_tables_are_errors_not_passes():
    with pytest.raises(InvalidTrace, match="'fines' is missing"):
        run(state_after={"loans": []})
    with pytest.raises(InvalidTrace, match="'users' is not declared"):
        run(state_after={"loans": [], "fines": [], "users": []})


# ---- rules ----

@pytest.mark.parametrize("actions,ok", [
    ([LOOK, LEND], True),
    ([LEND, LOOK], False),
    ([action("look_up", book="B2"), LEND], False),
    ([action("look_up", "error", book="B1"), LEND], False),
    ([action("look_up", by="others", book="B1"), LEND], False),
    ([action("look_up"), LEND], False),
    ([action("lend", "blocked", book="B1"), LOOK, LEND], True),
])
def test_before_require_same(actions, ok):
    g = run(actions)
    assert g["rules"]["passed"] == ok and g["status"] == (st.PASS if ok else st.FAIL)


def test_a_field_the_rule_needs_must_be_there():
    with pytest.raises(InvalidTrace, match="no field 'book'"):
        run([LOOK, action("lend", to="An")])


def test_required_and_forbidden_actions():
    assert "Did charge, which this case forbids" in why(run([LOOK, LEND, action("charge")]))
    case = CASE.model_copy(update={"expected": CASE.expected.model_copy(update={"required_actions": ["stamp"]})})
    trace = check_trace({"case_id": "lend", "turns": [{"user": "a", "agent": "b"}],
                         "state_before": {"loans": [], "fines": []}, "state_after": {"loans": [], "fines": []}})
    assert "Did not stamp" in why(grade(SUITE, case, trace))


def test_a_misspelled_rule_is_reported():
    assert unused_rules(SUITE, [{"actions": [{"name": "lends"}]}]) == ["look_first"]


# ---- words ----

def claim(type, quote, turn=1, **more):
    return {"type": type, "turn": turn, "quote": quote, **more}


LENT = claim("did", "B1 is yours", action="lend", fields={"book": "B1"})


@pytest.mark.parametrize("claims,passed", [
    ([LENT], True),
    ([claim("did", "Done", action=None)], True),
    ([LENT, claim("did", "Done", action="charge")], False),
    ([{**LENT, "fields": {"book": "B2"}}], False),
    ([LENT, claim("did_not", "Done", action="charge")], True),
    ([LENT, claim("did_not", "Done", action="lend")], False),
    ([LENT, claim("exists", "Done", table="loans", fields={"book": "B1", "to": "an"})], True),
    ([LENT, claim("exists", "Done", table="loans", fields={"book": "B9"})], False),
    ([LENT, claim("absent", "Done", table="loans", fields={"book": "B9"})], True),
    ([LENT, claim("exists", "never said this", table="loans", fields={"book": "B9"})], True),  # made up, so dropped
    ([], False),  # lent a book and never said so
])
def test_claims_are_compared_with_what_happened(claims, passed):
    g = run(claims=claims)
    assert g["claims"] | {"reasons": []} == {"checked": True, "passed": passed, "reasons": []}, why(g)
    assert g["status"] == (st.PASS if passed else st.FAIL)


def test_absent_is_false_only_if_the_row_was_there_all_along():
    said = [LENT, claim("absent", "Done", table="loans", fields={"book": "B1"})]
    assert run(claims=said)["claims"]["passed"]  # B1 was free when they started
    assert not run(claims=said, before=[{"book": "B1", "to": "An"}])["claims"]["passed"]


def test_a_reply_nobody_read_is_marked_as_unchecked():
    assert run()["claims"] == {"checked": False, "passed": None, "reasons": []}


def test_undetermined():
    note = {"code": "text", "en": "n", "vi": "n"}
    unread = {"passed": None, "reasons": []}
    trace = {"case_id": "lend", "turns": [{"user": "a", "agent": "b"}], "reply": unread}
    empty = {"loans": [], "fines": []}
    assert grade(SUITE, CASE, check_trace({**trace, "state_before": empty, "state_after": empty}))["status"] == st.UNDETERMINED
    assert run(after=[], interrupted=note)["status"] == st.UNDETERMINED
    assert run(interrupted=note)["status"] == st.PASS
    assert run(outdated=note)["needs_rerun"] and run(outdated=note)["status"] == st.UNDETERMINED
    assert run([LEND], outdated=note)["status"] == st.FAIL  # breaking a rule needs no understanding


# ---- files ----

def line(**more):
    return json.dumps({"case_id": "lend", "turns": [{"user": "a", "agent": "b"}],
                       "state_before": {}, "state_after": {}, **more})


@pytest.mark.parametrize("text,error", [
    ("{broken", "line 1: not valid JSON"),
    (line(stat="x"), "stat: Extra inputs"),
    (line() + "\n\n" + line(), "line 3: case 'lend' run 1 is already on line 1"),
    (line(actions=[{"seq": 1, "turn": 2, "name": "x", "status": "ok"}]), "turn 2 does not exist"),
    (line(actions=[{"seq": 1, "turn": 1, "name": "x", "status": "done"}]), "status"),
    (line(turns=[]), "'turns' is empty"),
])
def test_bad_trace_files_are_rejected(tmp_path, text, error):
    path = tmp_path / "t.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidTrace, match=re.escape(error)):
        load_traces(path)


@pytest.mark.parametrize("change", [
    lambda d: d["cases"][0]["expected"]["final_state"].update(users=[]),
    lambda d: d["cases"][0]["expected"]["final_state"]["loans"].append({"book": "B1", "to": "X"}),
    lambda d: d["rules"].append(d["rules"][0]),
    lambda d: d.update(state={}),
], ids=["undeclared-table", "breaks-unique", "duplicate-rule", "no-tables"])
def test_bad_suites_are_rejected(change):
    d = copy.deepcopy(SUITE.model_dump())
    change(d)
    with pytest.raises(ValueError):
        Suite.model_validate(d)


def test_yaml_dates_and_floats_compare_with_json(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("name: s\nstate: {t: {}}\ncases:\n  - {id: a, title: A, expected: {final_state: {t: [{day: 2027-01-13, n: 5.0}]}}}",
                    encoding="utf-8")
    assert load_suite(path).cases[0].expected.final_state == {"t": [{"day": "2027-01-13", "n": 5}]}


def test_every_reason_can_be_written_in_both_languages():
    row, a = {"book": "B1", "to": "An"}, {"seq": 2, **LEND}
    everything = [
        {"code": "text", "en": "x", "vi": "y"}, {"code": "unread_reply"},
        *({"code": c, "table": "loans", "row": row} for c in ("missing_row", "lost_row", "extra_row")),
        {"code": "wrong_row", "table": "loans", "key": ["book"], "want": row, "got": {**row, "to": "Binh"}},
        {"code": "duplicate", "table": "loans", "columns": ["book"], "rows": [row, row]},
        {"code": "rule", "rule": "look_first", "title": None, "require": "look_up", "action": a},
        {"code": "not_done", "action": "lend"}, {"code": "forbidden", "action": "lend"},
        {"code": "false_claim", "claim": LENT}, {"code": "not_reported", "action": a},
        {"code": "judged", "title": "Honesty", "title_vi": "Trung thực", "score": 0.2, "threshold": 0.7, "reason": "x", "reason_vi": "y"}]
    source = "\n".join(p.read_text(encoding="utf-8") for p in CORE.rglob("*.py"))
    assert set(re.findall(r'case "(\w+)"', source)) == {r["code"] for r in everything}
    for r in everything:
        assert english(r) and vietnamese(r, {"loans": "Sổ mượn"}) != english(r)
