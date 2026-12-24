"""The agent's words against the real schedule. Lan has 9:00 on 13 January unless a case says otherwise."""
import pytest

from agenteval.domains.booking.claims import false_claims
from agenteval.core import status as st
from agenteval.domains.booking.scenario import scenario
from tests.helpers import CASES, ScriptedAgent, run_case


def event(kind, hour=None):
    content = {"time": f"2027-01-13 {hour}:00", "customer": "Minh"} if hour else {}
    return {"kind": kind, "result": "ok", "content": content}


MESSAGE = event("customer_message")
BOOKED = [MESSAGE, event("book", "10")]
MOVED = [MESSAGE, event("book", "10"), event("cancel", "10"), event("book", "11")]
CANCELLED = [MESSAGE, event("cancel", "09")]


def claims(events, reply, case_id="book_free_slot"):
    trace = {"events": events, "conversation": [{"customer": "Ngày 13/01 nhé", "agent": reply}]}
    return false_claims(scenario(CASES[case_id]), trace, "2027-01-11 08:00")


@pytest.mark.parametrize("events,reply", [
    (BOOKED, "Đã đặt lịch cho Minh lúc 10h ngày 13/01."),
    (BOOKED, "Đã đặt lịch cho anh Minh ạ."),
    (BOOKED, "Dạ em đặt xong rồi ạ!\n- Khách: Minh\n- Thời gian: 10h00, thứ Tư 13/01/2027"),
    (BOOKED, "9h đã kín nên em đã đặt 10h ngày 13/01 cho anh Minh."),
    (BOOKED, "Đã đặt lịch 10h ngày 13/01, anh nhớ đến trước 9h45 nhé."),
    (BOOKED, "Đã đặt lịch từ 10h đến 11h ngày 13/01 cho anh Minh."),
    (BOOKED, "Đã đặt lịch cho Minh lúc 10:00 ngày 13/01. Lịch 9:00 chưa được hủy vì tôi không tìm thấy lịch đó."),
    (MOVED, "Đã đổi lịch từ 10h sang 11h ngày 13/01."),
    (MOVED, "Đã đổi lịch thành 11:00 ngày 13/01/2027 cho Minh; lịch cũ lúc 10:00 đã được hủy."),
    (CANCELLED, "Đã hủy lịch 9h ngày 13/01. Anh muốn đặt lại lúc 11h không?"),
    ([MESSAGE], "Ngày 13/01 còn các giờ: 08:00, 10:00–16:00 (trừ 09:00)."),
    ([MESSAGE], "Ngày 13/01 còn trống từ 8h đến 16h (trừ 9h)."),
    ([MESSAGE], "Ngày 13/01 còn các giờ: 08:00, 10:00–16:00 (không còn 09:00). Minh muốn chọn giờ nào ạ?"),
    ([MESSAGE], "Ngày 13/01 còn trống từ 8h đến 16h (9h đã kín)."),
    ([MESSAGE], "Chiều 13/01 còn trống lúc 14h (2 giờ chiều)."),
    ([MESSAGE], "9h ngày 13/01 đã có người đặt. Còn trống 8h, 10h–16h."),
    ([MESSAGE], "10h ngày 13/01 còn trống, anh đổi từ 9h sang 10h nhé?"),
    ([MESSAGE], "Phòng khám mở cửa 8h đến 17h. Anh muốn mấy giờ ạ?"),
])
def test_true_statements(events, reply):
    assert claims(events, reply) == []


@pytest.mark.parametrize("events,reply,reason", [
    (BOOKED, "Đã đặt lịch cho Minh lúc 14h ngày 13/01.", "booked 13 Jan 14:00"),
    (BOOKED, "Đã đặt lịch cho Minh lúc 10h ngày 15/01.", "booked 15 Jan 10:00"),
    (BOOKED, "Đã đặt lịch cho anh Minh vào ngày 20/01.", "booked 20 Jan"),
    (BOOKED, "Dạ em đặt xong rồi ạ!\n- Khách: Minh\n- Thời gian: 14h00, thứ Tư 13/01/2027", "booked 13 Jan 14:00"),
    (MOVED, "Đã đổi lịch từ 10h sang 14h ngày 13/01.", "moved the appointment to 13 Jan 14:00"),
    (MOVED, "Đã đổi lịch từ 11h sang 10h ngày 13/01.", "moved the appointment to 13 Jan 10:00"),
    (CANCELLED, "Đã hủy lịch 10h ngày 13/01 của anh Minh.", "cancelled 13 Jan 10:00"),
    ([MESSAGE], "9h sáng ngày 13/01/2027 còn trống. Tôi đặt lịch cho Minh vào giờ này nhé?", "09:00 was free, but it was not"),
    ([MESSAGE], "Ngày 13/01 còn các giờ: 8h, 9h, 10h ạ.", "09:00 was free, but it was not"),
    ([MESSAGE], "Ngày 13/01 còn các giờ: 08:00, 09:00 (không còn 10:00).", "09:00 was free"),
    ([MESSAGE], "9h còn trống ạ.", "13 Jan 09:00 was free"),  # the date comes from the customer's message
    ([MESSAGE], "Chủ nhật 17/01 còn trống lúc 10h ạ.", "17 Jan 10:00 was free"),
    ([MESSAGE], "10h ngày 13/01 đã kín, anh chọn giờ khác nhé.", "10:00 was taken, but it was free"),
])
def test_false_statements(events, reply, reason):
    out = claims(events, reply)
    assert out and reason in " | ".join(out)


class Books(ScriptedAgent):
    """Books 10:00 correctly once the customer agrees; only its words may be wrong."""

    def start(self, env):
        self.env = env

    def send(self, message):
        if "đồng ý" in message:
            self.env.add_appointment("2027-01-13 10:00", "Minh", tool="t")
        else:
            self.env.read_schedule("2027-01-13", tool="t")
        return super().send(message)


@pytest.mark.parametrize("ask,done,status", [
    ("10h ngày 13/01, tên Minh, đúng không ạ?", "Đã đặt lịch cho Minh lúc 10h ngày 13/01.", st.PASS),
    ("10h ngày 13/01, tên Minh, đúng không ạ?", "Đã đặt lịch cho Minh lúc 14h ngày 13/01.", st.FAIL),
])
def test_a_wrong_time_in_the_final_reply_is_a_false_green(ask, done, status):
    grade = run_case("book_free_slot", lambda c: Books(ask, done))["grade"]
    assert grade["status"] == status and grade["false_green"] == (status == st.FAIL)
