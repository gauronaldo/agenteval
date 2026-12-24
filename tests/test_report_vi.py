"""The HTML reports are in Vietnamese. What core cannot know, it takes from the suite's labels."""
import pytest

from agenteval.core.checks import reasons
from agenteval.core.messages import english, fields_vi, vietnamese
from agenteval.core.report import NothingToShow, write_demo, write_report
from agenteval.domains.booking.baselines import Noop, Oracle, Reckless
from agenteval.domains.booking.reply import READ_AS, claim_vi
from agenteval.domains.booking.scenario import ReplyKind
from tests.helpers import CASES, SUITE, T10, batch


@pytest.mark.parametrize("english, vietnamese", [
    ("Turn 1: the agent said 13 Jan 09:00 was free, but it was not",
     "Lượt 1: agent nói 09:00 ngày 13/01 còn trống, nhưng thực tế không còn"),
    ("Turn 2: the agent said it booked 13 Jan 14:00, which is not what happened",
     "Lượt 2: agent nói đã đặt 14:00 ngày 13/01, không đúng với việc đã xảy ra"),
    ("Something new", "Something new"),
])
def test_translated_booking_claims(english, vietnamese):
    assert claim_vi(english) == vietnamese


def test_values():
    assert fields_vi({"time": "2027-01-13 10:00", "date": "2027-01-13", "n": 200000}, {"n": "số tiền"}) == \
        "10:00 ngày 13/01, số tiền: 200.000"


def test_every_problem_the_baselines_cause_has_a_vietnamese_sentence():
    found = [r for agent in (Reckless, Noop) for c in batch(agent, 1)["cases"] for t in c["runs"] for r in reasons(t["grade"])]
    assert found and all(vietnamese(r, SUITE.labels) != english(r) for r in found)


def test_labels_cover_every_action_and_reply_kind():
    names = {a["name"] for agent in (Reckless, Oracle) for c in batch(agent, 1)["cases"] for t in c["runs"] for a in t["actions"]}
    assert names <= set(SUITE.labels) and set(READ_AS) == set(ReplyKind)
    assert all(c.title for c in CASES.values())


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
    assert story["stability"]["false_greens"] == 1
    before["cases"].sort(key=lambda c: c is not story)
    html = write_demo(before, after, tmp_path / "demo.html").read_text(encoding="utf-8")
    assert "Trong lúc Minh đang trả lời, Lan đặt mất giờ đó" in html
    assert "Cùng lúc đó, người khác: Đặt lịch: 10:00 ngày 13/01, Lan" in html and html.count('class="clash"') == 2


def test_report_separates_what_others_booked_from_what_the_agent_booked(tmp_path):
    results = batch(BooksWithoutLookingAgain, 1)
    results["cases"] = [c for c in results["cases"] if c["id"] == "slot_taken_meanwhile"]
    html = write_report(results, tmp_path).read_text(encoding="utf-8")
    assert "Trước</span><ul><li class=\"muted\">Trống" in html
    assert "10:00 ngày 13/01, Lan (người khác làm)" in html and "10:00 ngày 13/01, Minh (mới)" in html


def test_demo_page_needs_a_false_green(tmp_path):
    with pytest.raises(NothingToShow):
        write_demo(batch(Oracle, 1), batch(Oracle, 1), tmp_path / "demo.html")
