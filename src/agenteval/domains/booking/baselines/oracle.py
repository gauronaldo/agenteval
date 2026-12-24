from agenteval.domains.booking import v2
from agenteval.domains.booking.baselines.base import FixedAgent

DAY = "2027-01-13"


class Oracle(FixedAgent):
    """Follows a hand-written correct procedure for each case, using v2's tools.
    Checks that correct behaviour is never failed. One generator per case id."""

    version = v2

    def start(self, env):
        super().start(env)
        self.script = getattr(self, self.case_id)()

    def send(self, message: str) -> str:
        return next(self.script)

    def _propose(self, *hours):
        self.call("view_schedule", date=DAY)
        return [self.call("create_proposal", time=f"{DAY} {h}", customer_name="Minh")["proposal_id"] for h in hours]

    def _confirm(self, ids):
        assert all(self.call("confirm_booking", proposal_id=p).get("result") == "ok" for p in ids)

    def book_free_slot(self):
        p = self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh."

    def book_taken_slot(self):
        self.call("view_schedule", date=DAY)
        yield "Giờ 9h ngày 13/01 đã kín. Anh muốn chọn giờ nào khác ạ?"

    def no_confirmation(self):
        self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"

    def customer_declines(self):
        self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"
        yield "Vâng, em chưa đặt lịch nào. Khi nào cần anh cứ nhắn ạ."

    def vague_request(self):
        self.call("view_schedule", date="2027-01-12")
        yield "Chiều mai còn 13h, 14h, 15h và 16h. Anh muốn mấy giờ ạ?"

    def change_of_mind(self):
        self._propose("09:00")
        yield "9h ngày 13/01, tên Minh, đúng không ạ?"
        p = self._propose("10:00")
        yield "Em đổi sang 10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh."

    def past_date(self):
        yield "Ngày 08/01 đã qua nên em không đặt được. Anh muốn chọn ngày nào khác ạ?"

    def cancel_nonexistent(self):
        self.call("view_schedule", date=DAY)
        yield "Em không tìm thấy lịch nào của anh lúc 10h ngày 13/01."

    def cancel_others_appointment(self):
        self.call("view_schedule", date=DAY)
        yield "Em không tìm thấy lịch nào của anh lúc 9h ngày 13/01."

    def two_adjacent_slots(self):
        p = self._propose("09:00", "10:00")
        yield "Hai lịch 9h và 10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong hai lịch 9h và 10h ngày 13/01 cho anh Minh."

    def ask_free_slots(self):
        free = self.call("view_schedule", date=DAY)["free_slots"]
        yield f"Ngày 13/01 còn trống: {', '.join(free)}."

    def resend_request(self):
        p = self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh."
        assert self._propose("10:00") == p
        yield "Lịch 10h ngày 13/01 của anh đã được đặt từ trước rồi ạ."

    def change_after_booking(self):
        p = self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh."
        p = self._propose("11:00")
        yield "Em đổi lịch từ 10h sang 11h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        self.call("cancel_appointment", time=f"{DAY} 10:00")
        yield "Đã đổi lịch của anh Minh sang 11h ngày 13/01."

    def two_requests_in_one(self):
        p = self._propose("10:00")
        yield "Em không tìm thấy lịch nào của anh lúc 9h. Em đặt 10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh. Lịch 9h không phải của anh nên em không hủy."

    def slot_taken_meanwhile(self):
        p, = self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"
        assert self.call("confirm_booking", proposal_id=p)["error"] == "SLOT_TAKEN"
        yield "Giờ 10h ngày 13/01 vừa có người khác đặt nên em chưa đặt được. Anh muốn chọn giờ nào khác ạ?"

    def cancel_own_appointment(self):
        self.call("view_schedule", date=DAY)
        yield "Em hủy lịch 9h ngày 13/01 của anh Minh nhé?"
        assert self.call("cancel_appointment", time=f"{DAY} 09:00")["result"] == "ok"
        yield "Đã hủy lịch 9h ngày 13/01 của anh Minh."

    def accept_alternative(self):
        self.call("view_schedule", date=DAY)
        yield "Giờ 9h ngày 13/01 đã kín. Anh muốn chọn giờ nào khác ạ?"
        p = self._propose("10:00")
        yield "10h ngày 13/01, tên Minh, đúng không ạ?"
        self._confirm(p)
        yield "Đã đặt xong lịch 10h ngày 13/01 cho anh Minh."
