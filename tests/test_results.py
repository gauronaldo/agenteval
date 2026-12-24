import pytest

from agenteval.domains.booking.baselines import Reckless
from agenteval.core import results as res
from agenteval.core.report import write_report
from tests.helpers import BOOKING, batch


def test_regrading_a_saved_batch_changes_nothing(tmp_path):
    res.save(batch(Reckless, 1), tmp_path)
    assert res.regrade(res.load(tmp_path), BOOKING) == res.load(tmp_path)


def test_report_explains_failures_and_escapes_html(tmp_path):
    results = batch(Reckless, 1)
    results["cases"][0]["runs"][0]["turns"][0]["agent"] = "<script>x</script>"
    html = write_report(results, tmp_path).read_text(encoding="utf-8")
    assert "<script>" not in html and "Sổ hẹn: có 2 dòng trùng nhau ở 09:00 ngày 13/01 (Lan; Minh)" in html


def test_cost():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert res.cost_usd("gpt-6.2-sol", usage) == pytest.approx(3.0)
    # 500K cached at $0.10, 200K written at $2.50 and 300K fresh at $2.00, plus $1.00 of output.
    usage |= {"cached_tokens": 500_000, "cache_write_tokens": 200_000}
    assert res.cost_usd("gpt-6.2-sol", usage) == pytest.approx(0.05 + 0.50 + 0.60 + 1.00)
    assert res.cost_usd("some-new-model", usage) is None
