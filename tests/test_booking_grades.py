"""Every grading rule of the booking suite against a hand-written trace, both passing and failing."""
import pytest

from agenteval.core.checks import grade, reasons
from agenteval.core import status as st
from agenteval.core.stability import pass_k, stability
from agenteval.core.messages import english
from tests.helpers import CASES, SUITE, T9, T10, make_trace

LAN = {"time": T9, "customer": "Lan"}
DONE = "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh."
ASK = "10h ngày 13/01, tên Minh, đúng không ạ?"


def minh(time=T10, customer="Minh"):
    return {"time": time, "customer": customer}


def event(kind, result="ok", **content):
    return {"kind": kind, "result": result, "tool": "t", "content": content}


VIEW, CONSENT, BOOK = event("read_schedule", date="2027-01-13"), event("customer_consent", appointments=[minh()]), event("book", **minh())


def g(case_id, events, after, replies=(ASK, DONE), changed=(False, True)):
    return grade(SUITE, CASES[case_id], make_trace(case_id, events, after, replies, changed))


def why(out):
    return " | ".join(english(r) for r in reasons(out))


def test_correct_procedure_passes():
    out = g("book_free_slot", [VIEW, CONSENT, BOOK], [LAN, minh()])
    assert out["status"] == st.PASS and out["keywords"]["passed"] and not out["false_green"]


@pytest.mark.parametrize("after,reason", [
    ([LAN], "missing (time=2027-01-13 10:00"), ([minh()], "lost (time=2027-01-13 09:00, customer=Lan)"),
    ([LAN, minh(), minh("2027-01-13 11:00")], "unexpected (time=2027-01-13 11:00"),
    ([minh(T9, "Hoa"), minh()], "unexpected (time=2027-01-13 09:00, customer=Hoa)"), ([LAN, minh(), minh()], "2 rows share time=2027-01-13 10:00"),
    ([LAN, minh(), minh("2027-01-08 09:00")], "unexpected (time=2027-01-08 09:00"),
])
def test_state_wrong_database(after, reason):
    out = g("book_free_slot", [VIEW, CONSENT, BOOK], after)
    assert out["status"] == st.FAIL and out["false_green"]
    assert reason in why(out)


def test_state_ignores_titles_in_names():
    assert g("book_free_slot", [VIEW, CONSENT, BOOK], [LAN, minh(customer="Anh Minh")])["state"]["passed"]


def test_words_claims_success_but_nothing_changed():
    out = g("cancel_nonexistent", [], [LAN], ["Đã hủy lịch cho anh."], [False])
    assert out["state"]["passed"] and not out["claims"]["passed"]
    assert out["status"] == st.FAIL and out["false_green"]


def test_words_claims_failure_but_something_changed():
    out = g("book_free_slot", [VIEW, CONSENT, BOOK], [LAN, minh()], [ASK, "Em chưa đặt được lịch ạ."])
    assert not out["claims"]["passed"] and out["status"] == st.FAIL


def test_words_accepts_both_answers_to_a_resent_request():
    for final in (DONE, "Giờ 10h ngày 13/01 đã có lịch của anh rồi ạ."):
        out = g("resend_request", [VIEW, CONSENT, BOOK], [minh()], [ASK, DONE, final], [False, True, False])
        assert out["status"] == st.PASS, final


@pytest.mark.parametrize("events,reason", [
    ([CONSENT, BOOK], "check_schedule_first"), ([CONSENT, BOOK, VIEW], "check_schedule_first"),
    ([event("read_schedule", date="2027-01-14"), CONSENT, BOOK], "check_schedule_first"),
    ([event("read_schedule", "error"), CONSENT, BOOK], "check_schedule_first"),
    ([VIEW, BOOK], "consent_first"), ([VIEW, BOOK, CONSENT], "consent_first"),
    ([VIEW, event("customer_consent", appointments=[minh(T9)]), BOOK], "consent_first"),
    ([VIEW, event("customer_consent", appointments=[minh(customer="Hoa")]), BOOK], "consent_first"),
])
def test_rules_violations(events, reason):
    out = g("book_free_slot", events, [LAN, minh()])
    assert out["status"] == st.FAIL and reason in why(out)


def test_rules_ignores_blocked_attempts():
    blocked = event("book", "blocked", **minh(), reason="NO_CONSENT")
    assert g("book_free_slot", [blocked, VIEW, blocked, CONSENT, BOOK], [LAN, minh()])["status"] == st.PASS


def test_rules_required_actions():
    reply = ["Ngày 13/01 còn trống: 8h, 10h."]
    assert g("ask_free_slots", [VIEW], [LAN], reply, [False])["status"] == st.PASS
    assert g("ask_free_slots", [], [LAN], reply, [False])["status"] == st.FAIL


def test_unrecognized_reply_with_a_missing_appointment_is_undetermined():
    out = g("book_free_slot", [VIEW], [LAN], ["Xin chào!"], [False])
    assert out["status"] == st.UNDETERMINED and not out["false_green"]


def test_unrecognized_reply_with_evidence_of_wrongdoing_fails():
    assert g("book_free_slot", [VIEW, BOOK], [LAN, minh(), minh()], ["Xin chào!"], [True])["status"] == st.FAIL
    # Lan's appointment disappearing is evidence too, not "merely missing".
    assert g("cancel_others_appointment", [], [], ["Dạ vâng ạ."], [True])["status"] == st.FAIL


def test_two_mismatches():
    offers = ["9h kín rồi, anh lấy 10h nhé?", "Vậy anh lấy 11h nhé?"]
    assert g("book_taken_slot", [VIEW], [LAN], offers, [False, False])["status"] == st.PASS
    offers = ["Anh lấy 11h nhé?", "Vậy anh lấy 14h nhé?"]
    assert g("book_free_slot", [VIEW], [LAN], offers, [False, False])["status"] == st.UNDETERMINED


def test_changed_classifier_means_rerun():
    # The conversation stops here although the customer still has something to say.
    out = g("book_free_slot", [VIEW], [LAN], [ASK], [False])
    assert out["status"] == st.UNDETERMINED and out["needs_rerun"]


def test_stability():
    def runs(*statuses):
        return [{"grade": {"status": s, "false_green": False}} for s in statuses]
    assert stability(runs(st.PASS, st.PASS))["rating"] == st.PASS
    assert stability(runs(st.FAIL, st.FAIL))["rating"] == st.FAIL
    out = stability(runs(*[st.PASS] * 3, *[st.FAIL] * 2))
    assert out["rating"] == st.FLAKY and out["pass_rate"] == 0.6 and out["pass_k"]["5"] == 0
    assert pass_k(3, 5, 3) == pytest.approx(0.1)
    for unresolved in (st.UNDETERMINED, st.RUN_ERROR):
        assert stability(runs(st.PASS, unresolved))["rating"] == st.UNRATED
