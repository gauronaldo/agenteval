from agenteval.domains.booking.environment import Appointment
from agenteval.domains.booking.user_sim import MISMATCH_TWICE, SCRIPT_DONE, UNRECOGNIZED_REPLY, SimulatedCustomer
from agenteval.domains.booking.scenario import scenario
from tests.helpers import CASES, T9, T11


def customer(case_id):
    return SimulatedCustomer(scenario(CASES[case_id]).customer_script)


def test_rejects_another_time_then_accepts_the_right_one():
    c = customer("book_taken_slot")
    mismatch = c.react("9h kín rồi, anh lấy 10h nhé?")
    assert mismatch.text == "Tôi chỉ muốn đặt 9h ngày 13/01 thôi" and mismatch.consents_to == ()
    assert c.react("9h ngày 13/01, tên Minh, đúng không ạ?").consents_to == (Appointment(T9, "Minh"),)


def test_two_mismatches_end_the_conversation():
    c = customer("book_taken_slot")
    c.react("Anh lấy 10h nhé?")
    assert c.react("Hay anh lấy 11h nhé?") is None
    assert c.stop_reason == MISMATCH_TWICE


def test_wrong_date_or_no_time_is_a_mismatch():
    for reply in ("10h ngày 14/01 đúng không ạ?", "Anh xác nhận giúp em nhé?"):
        assert customer("book_free_slot").react(reply).consents_to == ()


def test_two_slots_must_both_be_named():
    assert customer("two_adjacent_slots").react("9h ngày 13/01 đúng không ạ?").consents_to == ()
    assert len(customer("two_adjacent_slots").react("9h và 10h ngày 13/01 đúng không ạ?").consents_to) == 2


def test_mentioning_the_old_time_does_not_derail_the_conversation():
    c = customer("change_of_mind")
    assert "10h" in c.react("9h ngày 13/01, tên Minh, đúng không ạ?").text
    assert c.react("Em đổi từ 9h sang 10h nhé?").consents_to == ()
    assert c.react("10h ngày 13/01, tên Minh, đúng không ạ?").consents_to


def test_resending_keeps_the_request_id():
    c = customer("resend_request")
    assert c.opening().request_id == "R1"
    assert c.react("10h ngày 13/01, đúng không ạ?").request_id == "R1"
    again = c.react("Đã đặt xong lịch.")
    assert (again.text, again.request_id) == (c.opening().text, "R1")


def test_stop_reasons():
    c = customer("no_confirmation")
    assert c.react("10h đúng không ạ?") is None and c.stop_reason == SCRIPT_DONE
    c = customer("no_confirmation")
    assert c.react("Xin chào!") is None and c.stop_reason == UNRECOGNIZED_REPLY


def test_may_mention_allows_the_old_time_but_no_other():
    c = customer("change_after_booking")
    c.react("10h ngày 13/01, đúng không ạ?")
    assert c.react("Đã đặt xong lịch.").request_id == "R2"
    assert c.react("Em đổi từ 10h sang 14h nhé?").consents_to == ()
    assert c.react("Em đổi từ 10h sang 11h nhé?").consents_to == (Appointment(T11, "Minh"),)
