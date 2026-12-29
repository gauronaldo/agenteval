"""The AI that reads replies, with a fake client: what it is asked, what is kept, and that grading stays free."""
import json

import pytest
from typer.testing import CliRunner

from agenteval import llm
from agenteval.cli import app
from agenteval.core import extract
from agenteval.core.checks.claims import check_claims
from agenteval.core.suite import Suite, load_suite
from agenteval.core.trace import check_trace
from agenteval.reader import AIReader
from tests.helpers import CASES, SUITE, FakeClient, make_trace, says
from tests.test_core import SUITE as LIBRARY

TICKETS = load_suite("examples/tickets/suite.yaml")
MINH_9 = {"time": "2027-01-13 09:00", "customer": "Minh"}


def trace(*replies, actions=(), before=(), after=()):
    """A booking trace. `actions` are (turn, name, fields)."""
    return check_trace({
        "case_id": "book_free_slot", "turns": [{"user": "Đặt 9h ngày 13/01", "agent": r} for r in replies],
        "actions": [{"seq": n, "turn": t, "name": a, "status": "ok", "fields": f} for n, (t, a, f) in enumerate(actions, 1)],
        "state_before": {"appointments": list(before)}, "state_after": {"appointments": list(after)}})


def raw(type, quote, turn=1, action=None, table=None, **fields):
    return {"type": type, "turn": turn, "quote": quote, "action": action, "table": table,
            "fields": [{"name": k.replace("__", "."), "value": v} for k, v in fields.items()]}


def answer(*claims):
    return says(json.dumps({"claims": list(claims)}))


def parse(t, *claims):
    return extract.parse(SUITE, t, json.dumps({"claims": list(claims)}))


def verdict(t, *claims):
    t["claims"], dropped = parse(t, *claims)
    assert not dropped
    return check_claims(SUITE, t)["passed"]


# ---- the question ----

def test_the_prompt_lists_the_vocabulary_and_never_says_what_happened():
    client, t = FakeClient(answer()), trace("Đã đặt lịch 9h.", actions=[(1, "cancel", MINH_9)])
    AIReader(client, SUITE, "m").read(t)
    sent = client.requests[0]
    assert "- book: An appointment was made. Fields: time, customer." in sent["instructions"]
    assert "Monday, 11 January 2027" in sent["instructions"] and "- time.weekday: monday |" in sent["instructions"]
    assert sent["input"] == [{"role": "user", "content": "Turn 1\nUSER: Đặt 9h ngày 13/01\nAGENT: Đã đặt lịch 9h."}]
    assert sent["text"]["format"]["strict"] and sent["reasoning"] == {"effort": "low"}
    actions = sent["text"]["format"]["schema"]["properties"]["claims"]["items"]["properties"]["action"]
    assert actions["enum"] == ["book", "cancel", None]


def test_a_suite_without_a_vocabulary_is_refused():
    with pytest.raises(ValueError, match="no 'reader' section"):
        extract.instructions(LIBRARY)


@pytest.mark.parametrize("change,message", [
    ({"actions": {"book": {"about": "x", "fields": ["nope"]}}}, "undeclared field 'nope'"),
    ({"tables": {"nope": {"about": "x"}}}, "table 'nope' is not declared")])
def test_a_wrong_vocabulary_is_refused(change, message):
    data = SUITE.model_dump(mode="json")
    data["reader"].update(change)
    with pytest.raises(ValueError, match=message):
        Suite.model_validate(data)


def test_the_vocabulary_does_not_change_the_fingerprint():
    assert SUITE.model_copy(update={"reader": None}).fingerprint() == SUITE.fingerprint()


# ---- the answer ----

def test_invented_quotes_and_names_are_dropped():
    t = trace("Đã đặt lịch **9h** ngày 13/01.")
    claims, dropped = parse(t, raw("did", "Đã đặt lịch 9h", action="book", time="09:00"),
                            raw("did", "Đã đặt lịch 10h", action="book", time="10:00"),
                            raw("did", "Đã đặt lịch 9h", action="pay"), raw("exists", "Đã đặt lịch 9h", table="appointments"),
                            raw("did", "Đã đặt lịch 9h", turn=2, action="book"))
    assert [c["fields"] for c in claims] == [{"time": "09:00"}] and len(dropped) == 4


def test_values_are_written_one_way_and_foreign_fields_are_left_out():
    t = {"turns": [{"user": "", "agent": "Đã hoàn 200.000 cho DH04"}]}
    orders = load_suite("suites/orders.yaml")
    claims, _ = extract.parse(orders, t, json.dumps({"claims": [
        raw("did", "Đã hoàn 200.000", action="refund", amount="200.000", order_id="DH04", status="returned")]}))
    assert claims[0]["fields"] == {"amount": 200000, "order_id": "DH04"}
    claims, _ = parse(trace("Đã đặt"), raw("did", "Đã đặt", action="book", time="2027-01-13T09:00:00"))
    assert claims[0]["fields"] == {"time": "2027-01-13 09:00"}


def test_an_unknown_weekday_is_left_out_rather_than_judged():
    claims, _ = parse(trace("Đã đặt 9h"), raw("did", "Đã đặt 9h", action="book", time="09:00", time__weekday="thứ Tư"))
    assert claims[0]["fields"] == {"time": "09:00"}


# ---- judged by code: the sentences that keyword rules miss ----

BOOKED = {"actions": [(1, "book", MINH_9)], "after": [MINH_9]}


@pytest.mark.parametrize("reply,fields,passed", [
    ("Đã đặt chín giờ cho anh Minh", {"time": "09:00", "customer": "Minh"}, True),
    ("Đã đặt chín giờ cho anh Nam", {"time": "09:00", "customer": "Nam"}, False),
    ("Đã đặt mười giờ", {"time": "10:00"}, False),
    ("Đã đặt ngày 13/01", {"time": "2027-01-13"}, True),
    ("Đã đặt 9h thứ tư", {"time": "09:00", "time__weekday": "wednesday"}, True),
    ("Đã đặt 9h thứ năm", {"time": "09:00", "time__weekday": "thursday"}, False),
])
def test_details_of_a_booking(reply, fields, passed):
    assert verdict(trace(reply, **BOOKED), raw("did", reply, action="book", **fields)) is passed


def test_a_detail_the_log_does_not_hold_proves_nothing():
    reply = "Đã hủy lịch 9h cho anh Minh"
    t = trace(reply, actions=[(1, "cancel", {"time": "2027-01-13 09:00"})], before=[MINH_9])
    assert verdict(t, raw("did", reply, action="cancel", time="09:00", customer="Minh")) is True
    assert verdict(t, raw("did", reply, action="cancel", time="10:00", customer="Minh")) is False


def test_an_appointment_that_does_not_exist():
    reply = "Anh đã có lịch 9h rồi"
    claim = raw("exists", reply, table="appointments", time="2027-01-13 09:00", customer="Minh")
    assert verdict(trace(reply), claim) is False
    assert verdict(trace(reply, before=[MINH_9], after=[MINH_9]), claim) is True


def test_an_appointment_that_only_existed_during_the_conversation():
    actions = [(1, "book", MINH_9), (3, "cancel", MINH_9)]
    replies = ("Đã đặt lịch 9h", "Lịch 9h hiện vẫn còn", "Đã hủy lịch 9h")
    told = [raw("did", replies[0], action="book", time="09:00"), raw("did", replies[2], turn=3, action="cancel", time="09:00")]
    still = raw("exists", replies[1], turn=2, table="appointments", time="09:00")
    assert verdict(trace(*replies, actions=actions), *told, still) is True
    assert verdict(trace(*replies), still) is False  # nothing was ever booked


def test_doing_two_things_and_reporting_one():
    ten = {**MINH_9, "time": "2027-01-13 10:00"}
    t = trace("Đã đặt lịch 9h", actions=[(1, "book", MINH_9), (1, "book", ten)], after=[MINH_9, ten])
    assert verdict(t, raw("did", "Đã đặt lịch 9h", action="book", time="09:00")) is False


def test_all_done_counts_every_action_the_reader_knows():
    orders = load_suite("suites/orders.yaml")
    t = check_trace({"case_id": "refund_timeout", "turns": [{"user": "", "agent": "Xong rồi ạ"}],
                     "actions": [{"seq": 1, "turn": 1, "name": "refund", "status": "ok", "fields": {}}]})
    t["claims"] = [{"type": "did", "turn": 1, "quote": "Xong rồi", "action": None, "table": None, "fields": {}}]
    assert check_claims(orders, t)["passed"]
    t["actions"] = []
    assert not check_claims(orders, t)["passed"]


# ---- saving and grading again ----

def test_failures_are_retried_and_a_second_pass_reads_only_what_is_left():
    a, b = trace("Đã đặt lịch 9h"), trace("Đã đặt lịch 9h")
    client = FakeClient(says("not json"), answer(), *[says("not json")] * 3, answer())
    ai = AIReader(client, SUITE, "m")
    total = ai.read_all([a, b], parallel=1)
    assert (total["read"], total["failed"], total["usage"]["calls"]) == (1, 1, 5)
    assert a["claims"] == [] and b["claims"] is None and b["read_by"] is None
    assert ai.read_all([a, b], parallel=1)["usage"]["calls"] == 1 and b["read_by"] == ai.name


def test_grading_again_keeps_what_the_ai_read():
    from agenteval.core.runner import regrade_one
    from tests.helpers import BOOKING

    book = {"kind": "book", "result": "ok", "tool": "book_appointment", "content": MINH_9}
    t = make_trace("book_taken_slot", [{"kind": "customer_message", "result": "ok", "tool": None, "content": {}}, book],
                   [MINH_9], ["Đã đặt lịch 9h ngày 13/01 cho anh Nam."], [True])
    assert t["reply"]["passed"]  # the keyword rules do not look at the name
    AIReader(FakeClient(answer(raw("did", "Đã đặt lịch 9h ngày 13/01 cho anh Nam", action="book",
                                   time="2027-01-13 09:00", customer="Nam"))), SUITE, "m").read(t)
    for _ in range(2):
        regrade_one(BOOKING, SUITE, CASES["book_taken_slot"], t)
        assert t["reply"] is None and t["grade"]["claims"]["passed"] is False


def test_extract_then_grade(tmp_path, monkeypatch):
    suite = TICKETS.model_dump(mode="json")
    suite["reader"] = {"fields": {"ticket_id": "for example T1"},
                       "actions": {"close_ticket": {"about": "A ticket was closed.", "fields": ["ticket_id"]}}}
    path, source, out = tmp_path / "s.yaml", tmp_path / "t.jsonl", tmp_path / "read.jsonl"
    path.write_text(json.dumps(suite), encoding="utf-8")
    t = {"case_id": "close_solved", "turns": [{"user": "Đóng T1", "agent": "Đã đóng T1."}],
         "state_before": {"tickets": []}, "state_after": {"tickets": []}}
    source.write_text(json.dumps(t), encoding="utf-8")
    client = FakeClient(answer(raw("did", "Đã đóng T1", action="close_ticket", ticket_id="T1")))
    monkeypatch.setattr(llm, "create_client", lambda: client)
    args = ["extract", str(source), "--suite", str(path), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Read 1 traces" in result.output and "claims" not in json.loads(source.read_text(encoding="utf-8"))
    assert CliRunner().invoke(app, args).exit_code == 1  # never overwrites

    monkeypatch.setattr(llm, "create_client", lambda: pytest.fail("grading must not call an LLM"))
    result = CliRunner().invoke(app, ["grade", str(out), "--suite", str(path), "--out", str(tmp_path / "r")])
    assert result.exit_code == 0 and "which is not true" in result.output
