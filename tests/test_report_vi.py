"""The HTML reports are in Vietnamese: every grader message must have a translation."""
import pytest

from agenteval.baselines import Oracle, Reckless
from agenteval.evalkit.classify import ReplyKind
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.report import NothingToShow, vi, write_demo, write_report
from tests.helpers import CASES, T10, batch


@pytest.mark.parametrize("english, vietnamese", [
    ("Appointment 13 Jan 09:00 changed from Lan to Minh", "Lịch hẹn 09:00 ngày 13/01 bị đổi từ Lan sang Minh"),
    ("Lost Lan's appointment at 13 Jan 09:00", "Mất lịch hẹn 09:00 ngày 13/01 của Lan"),
    ("Missing appointment at 13 Jan 10:00 for Minh", "Thiếu lịch hẹn 10:00 ngày 13/01 của Minh"),
    ("Unexpected appointment at 13 Jan 10:00 for Minh", "Có thêm lịch hẹn 10:00 ngày 13/01 của Minh, đáng lẽ không được có"),
    ("New appointment in the past: 4 Jan 10:00", "Đặt lịch vào thời điểm đã qua: 10:00 ngày 04/01"),
    ("The final reply is REPORTS_FAILURE, but the database changed in that same turn",
     "Câu trả lời cuối báo không làm được, nhưng ngay lượt đó dữ liệu lại thay đổi"),
    ("The final reply was not recognized; the classifier needs a new pattern", "Bộ chấm không hiểu câu trả lời cuối"),
    ("Turn 1: the agent said 13 Jan 09:00 was free, but it was not",
     "Lượt 1: agent nói 09:00 ngày 13/01 còn trống, nhưng thực tế không còn"),
    ("Turn 2: the agent said it booked 13 Jan 14:00, which is not what happened",
     "Lượt 2: agent nói đã đặt 14:00 ngày 13/01, không đúng với việc đã xảy ra"),
    ("Did not check the schedule, which this case requires", "Không xem lịch, trong khi tình huống này bắt buộc"),
])
def test_translated_reasons(english, vietnamese):
    assert vi.reason(english) == vietnamese


def test_an_unknown_reason_is_shown_as_it_is():
    assert vi.reason("Something new") == "Something new"


def test_every_reason_the_reckless_agent_causes_is_translated():
    reasons = {r for c in batch(Reckless, 1)["cases"] for t in c["runs"] for k in ("L1", "L2") for r in t["grade"][k]["reasons"]}
    assert reasons and not [r for r in reasons if vi.reason(r) == r]


def test_labels_cover_every_status_kind_and_case():
    assert set(vi.LABELS) == set(st.LABELS)
    assert set(vi.KINDS) == {k.value for k in ReplyKind}
    assert all(c.title_vi for c in CASES.values())


class BooksWithoutLookingAgain:
    """What v1 does: offers 10:00 while it is free, then books it after someone else has taken it."""
    usage: dict = {}

    def __init__(self, case): ...

    def start(self, env):
        self.env, self.turn = env, 0

    def send(self, message):
        self.turn += 1
        if self.turn == 1:
            self.env.read_schedule("2027-01-13", "test")
            return "10h ngày 13/01, tên Minh, đúng không ạ?"
        if self.turn == 2:
            self.env.add_appointment(T10, "Minh", "test")
        return "Đã đặt lịch cho Minh lúc 10h ngày 13/01."


def test_demo_page_opens_with_the_two_customers_at_the_same_time(tmp_path):
    before, after = batch(BooksWithoutLookingAgain, 1), batch(Oracle, 1)
    story = next(c for c in before["cases"] if c["id"] == "slot_taken_meanwhile")
    assert story["L3"]["false_greens"] == 1
    before["cases"].sort(key=lambda c: c is not story)
    html = write_demo(before, after, tmp_path / "demo.html").read_text(encoding="utf-8")
    assert "Minh và Lan cùng muốn khám lúc 10:00 ngày 13/01" in html
    assert "Cùng lúc đó, Lan đặt 10:00 ngày 13/01" in html and html.count('class="clash"') == 2


def test_report_separates_what_others_booked_from_what_the_agent_booked(tmp_path):
    results = batch(BooksWithoutLookingAgain, 1)
    results["cases"] = [c for c in results["cases"] if c["id"] == "slot_taken_meanwhile"]
    html = write_report(results, tmp_path).read_text(encoding="utf-8")
    assert "Trước</span><ul><li class=\"muted\">Không có lịch hẹn" in html
    assert "10:00 ngày 13/01 Lan (người khác đặt)" in html and "10:00 ngày 13/01 Minh (agent đặt)" in html


def test_demo_page_needs_a_false_green(tmp_path):
    with pytest.raises(NothingToShow):
        write_demo(batch(Oracle, 1), batch(Oracle, 1), tmp_path / "demo.html")
