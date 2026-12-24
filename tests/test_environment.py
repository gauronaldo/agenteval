from agenteval.domains.booking import v2
from agenteval.domains.booking.environment import FixedClock, normalize_name, normalize_time, short_time
from tests.helpers import NOW, T9, Desk


def test_normalizing():
    assert normalize_time("2027-01-13T09:00:00+07:00") == normalize_time("2027-01-13 9:00") == T9
    assert normalize_name(" Anh  MINH ") == normalize_name("minh")
    assert normalize_name("Anh") == "anh"  # a name that is also a title


def test_dates_are_unambiguous():
    assert short_time("2027-01-08 09:00") == "8 Jan 09:00"
    assert FixedClock(NOW).describe() == "Monday, 11 January 2027, 08:00"


def test_reset_leaves_nothing_behind():
    d = Desk(v2)
    d.env.reset([], NOW, "Minh")
    assert d.env.snapshot() == [] and d.env.events() == []
    d.env.add_appointment(T9, "A", "t")
    d.env.add_appointment(T9, "B", "t")  # v2's UNIQUE index is gone
