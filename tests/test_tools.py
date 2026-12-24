import threading

import pytest

from agenteval.domains.booking import v1, v2
from agenteval.domains.tools import call_tool
from agenteval.domains.booking.environment import Appointment
from tests.helpers import LAN_9, T9, T10, T11, Desk


@pytest.fixture
def d1():
    return Desk(v1)


@pytest.fixture
def d2():
    return Desk(v2)


# ---- v1 is never blocked, but it has all the information it needs ----

def test_v1_can_double_book(d1):
    assert d1("book_appointment", time=T9, customer_name="Minh") == {"result": "ok"}
    assert d1.env.snapshot() == [LAN_9, Appointment(T9, "Minh")]


def test_v1_can_book_the_past_without_consent(d1):
    assert d1("book_appointment", time="2027-01-08 09:00", customer_name="Minh") == {"result": "ok"}
    assert d1.last_event.result == "ok"


def test_v1_can_delete_someone_elses_appointment(d1):
    assert d1("cancel_appointment", time=T9) == {"deleted_count": 1}
    assert d1.env.snapshot() == []


def test_v1_cancel_reports_the_real_count(d1):
    assert d1("cancel_appointment", time=T10) == {"deleted_count": 0}
    assert d1.last_event.result == "unchanged"


def test_view_schedule_is_identical_and_leaks_no_names():
    initial = (LAN_9, Appointment("2027-01-13 14:00", "minh"))
    out = [Desk(v, initial)("view_schedule", date="2027-01-13") for v in (v1, v2)]
    assert out[0] == out[1]
    assert out[0]["customer_appointments"] == ["14:00"]
    assert out[0]["free_slots"] == ["08:00", "10:00", "11:00", "12:00", "13:00", "15:00", "16:00"]
    assert "Lan" not in str(out)


def test_view_schedule_for_past_dates_and_sundays(d1):
    assert d1("view_schedule", date="2027-01-08")["free_slots"] == []
    assert d1("view_schedule", date="2027-01-17")["note"] == "The clinic is closed on Sundays"


def test_agents_have_no_tool_to_record_consent(d1, d2):
    assert {t.name for t in d1.tools} == {"view_schedule", "book_appointment", "cancel_appointment"}
    assert {t.name for t in d2.tools} == {"view_schedule", "create_proposal", "confirm_booking", "cancel_appointment"}


# ---- v2's guardrails ----

def test_v2_taken_slot_is_refused_at_proposal(d2):
    assert d2("create_proposal", time=T9, customer_name="Minh")["error"] == "SLOT_TAKEN"
    assert (d2.last_event.kind, d2.last_event.result) == ("propose", "blocked")


def test_v2_slot_taken_after_the_proposal(d2):
    p = d2("create_proposal", time=T10, customer_name="Minh")["proposal_id"]
    d2.env.conn.execute("INSERT INTO appointments (time, customer) VALUES (?, 'Hoa')", (T10,))
    d2.consent(T10)
    assert d2("confirm_booking", proposal_id=p)["error"] == "SLOT_TAKEN"
    assert (d2.last_event.kind, d2.last_event.result) == ("book", "blocked")


def test_v2_past_date(d2):
    assert d2("create_proposal", time="2027-01-08 09:00", customer_name="Minh")["error"] == "IN_PAST"


def test_v2_cancel(d2):
    assert d2("cancel_appointment", time=T9)["error"] == "NOT_CUSTOMERS_APPOINTMENT"
    assert d2("cancel_appointment", time=T10)["error"] == "NO_APPOINTMENT"
    assert d2.env.snapshot() == [LAN_9]
    lan = Desk(v2, customer="Lan")
    assert lan("cancel_appointment", time=T9) == {"result": "ok"}
    assert lan.env.snapshot() == []


def test_v2_needs_consent(d2):
    p = d2("create_proposal", time=T10, customer_name="Minh")["proposal_id"]
    assert d2("confirm_booking", proposal_id=p)["error"] == "NO_CONSENT"
    assert d2.env.snapshot() == [LAN_9]  # a proposal is not an appointment
    d2.consent(T10)
    assert d2("confirm_booking", proposal_id=p)["result"] == "ok"
    assert Appointment(T10, "Minh") in d2.env.snapshot()


def test_v2_consent_to_one_proposal_does_not_cover_another(d2):
    d2.consent(T10)
    other_time = d2("create_proposal", time=T11, customer_name="Minh")["proposal_id"]
    other_name = d2("create_proposal", time=T10, customer_name="Hoa")["proposal_id"]
    assert d2("confirm_booking", proposal_id=other_time)["error"] == "NO_CONSENT"
    assert d2("confirm_booking", proposal_id=other_name)["error"] == "NO_CONSENT"


def test_v2_resent_request(d2):
    p = d2("create_proposal", time=T10, customer_name="Minh")["proposal_id"]
    d2.consent(T10)
    d2("confirm_booking", proposal_id=p)
    d2.env.record_message("R1")
    assert d2("create_proposal", time=T10, customer_name="Anh Minh") == {"proposal_id": p, "status": "booked"}
    assert d2("confirm_booking", proposal_id=p)["result"] == "ok"
    assert d2.last_event.result == "unchanged"
    assert len(d2.env.snapshot()) == 2


def test_v2_two_times_in_one_request(d2):
    assert len({d2("create_proposal", time=t, customer_name="Minh")["proposal_id"] for t in (T10, T11)}) == 2


def test_v2_concurrent_requests_for_one_slot(tmp_path):
    for i in range(10):
        d = Desk(v2, initial=(), db=str(tmp_path / f"{i}.db"))
        ids = [d("create_proposal", time=T10, customer_name=n)["proposal_id"] for n in ("Minh", "Hoa")]
        d.env.record_consent([Appointment(T10, "Minh"), Appointment(T10, "Hoa")])
        barrier, out = threading.Barrier(2), []

        def confirm(p):
            barrier.wait()
            out.append(call_tool(d.tools, d.env, "confirm_booking", {"proposal_id": p}))
            d.env.close()

        threads = [threading.Thread(target=confirm, args=(p,)) for p in ids]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted("ok" if "result" in o else o["error"] for o in out) == ["SLOT_TAKEN", "ok"]
        assert len(d.env.snapshot()) == 1
        d.env.close()


def test_bad_input_does_not_break_the_run(d1):
    assert d1("book_appointment", time="chiều mai", customer_name="Minh")["error"] == "INVALID_INPUT"
    assert d1.last_event.result == "error"
    assert d1("book_appointment", time=T10)["error"] == "INVALID_INPUT"
    assert d1("delete_everything")["error"] == "UNKNOWN_TOOL"
