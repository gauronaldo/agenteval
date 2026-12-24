from pathlib import Path

import pytest
from typer.testing import CliRunner

from agenteval import cli
from agenteval.domains import llm
from agenteval.domains.booking import v1
from agenteval.core import results as res
from agenteval.core import status as st
from tests.helpers import VIEW, FakeClient, calls, says

BASELINE = Path("runs/baseline")


@pytest.fixture
def client(monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(llm, "create_client", lambda: c)
    return c


def invoke(*args):
    return CliRunner().invoke(cli.app, [str(a) for a in args])


def test_run_then_rerun_an_errored_run(tmp_path, client):
    client.script = [calls(VIEW), says("Hmm.")]
    r = invoke("run", "--suite", "booking", "--agent", "v1", "--case", "ask_free_slots", "--runs", 1, "--model", "gpt-6.2-sol", "--out", tmp_path)
    assert r.exit_code == 0, r.output
    results = res.load(tmp_path)
    assert results["cases"][0]["stability"]["rating"] == st.UNRATED
    assert results["meta"]["agent_config"]["prompt"] == v1.PROMPT

    results["cases"][0]["runs"][0]["run_error"] = "529"
    res.save(results, tmp_path)
    client.script = [calls(VIEW), says("Ngày 13/01 còn trống 8h.")]
    r = invoke("regrade", tmp_path, "--rerun")
    results = res.load(tmp_path)
    assert r.exit_code == 0 and results["cases"][0]["stability"]["rating"] == st.PASS, r.output
    assert results["meta"]["usage"]["calls"] == 4  # the first attempt still counts


def test_rerun_refuses_a_changed_prompt(tmp_path, client, monkeypatch):
    client.script = [calls(VIEW), says("Ngày 13/01 còn trống 8h.")]
    invoke("run", "--suite", "booking", "--agent", "v1", "--case", "ask_free_slots", "--runs", 1, "--out", tmp_path)
    results = res.load(tmp_path)
    results["cases"][0]["runs"][0]["run_error"] = "529"
    res.save(results, tmp_path)
    monkeypatch.setattr(v1, "PROMPT", "something else")
    r = invoke("regrade", tmp_path, "--rerun")
    assert r.exit_code == 1 and "have changed" in r.output


def test_exit_codes(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    assert invoke("run", "--suite", "booking", "--agent", "oracle", "--runs", 1, "--out", good).exit_code == 0
    assert invoke("run", "--suite", "booking", "--agent", "reckless", "--runs", 1, "--out", bad).exit_code == 0
    assert invoke("gate", good, good).exit_code == 0
    assert invoke("gate", good, bad).exit_code == 1
    assert invoke("diff", good, bad).exit_code == 0
    assert invoke("validate").exit_code == invoke("sanity").exit_code == 0
    assert invoke("diff", good, tmp_path / "missing").exit_code == 1
    assert invoke("run", "--suite", "booking", "--agent", "oracle", "--case", "nope").exit_code == 1


def test_grade_an_outside_agent(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    example = ("examples/tickets/traces.jsonl", "--suite", "examples/tickets/suite.yaml")
    r = invoke("grade", *example, "--out", tmp_path)
    assert r.exit_code == 0, r.output
    status = {(c["id"], t["run"]): t["grade"]["status"] for c in res.load(tmp_path)["cases"] for t in c["runs"]}
    assert status == {("close_solved", 1): st.PASS, ("close_solved", 2): st.FAIL, ("close_solved", 3): st.FAIL,
                      ("close_someone_elses", 1): st.PASS, ("close_someone_elses", 2): st.FAIL}
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "T1 đang là “đang mở”" in html and "T1, đã đóng, người xử lý: An (đã đổi)" in html
    assert invoke("regrade", tmp_path).exit_code == invoke("gate", tmp_path, tmp_path).exit_code == 0

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    for bad in ((empty, *example[1:]), (example[0], "--suite", "booking"), (example[0], "--suite", "nope.yaml")):
        assert invoke("grade", *bad, "--out", tmp_path).exit_code == 1


def test_a_case_without_traces_does_not_pass(tmp_path):
    one = tmp_path / "one.jsonl"
    with open("examples/tickets/traces.jsonl", encoding="utf-8") as f:
        one.write_text(f.readline(), encoding="utf-8")
    r = invoke("grade", one, "--suite", "examples/tickets/suite.yaml", "--out", tmp_path)
    assert "1/2 pass every run" in r.output and "no traces" in r.output
    assert invoke("gate", tmp_path, tmp_path).exit_code == 1


def test_results_in_the_old_format_are_read_but_never_overwritten(tmp_path):
    before = (BASELINE / "results.json").read_bytes()
    assert invoke("gate", BASELINE, BASELINE).exit_code == 0
    for command in ("regrade", "report"):
        r = invoke(command, BASELINE)
        assert r.exit_code == 1 and "never overwritten" in r.output
    assert invoke("regrade", BASELINE, "--out", tmp_path).exit_code == 0
    assert (BASELINE / "results.json").read_bytes() == before
    old, new = res.load(BASELINE), res.load(tmp_path)
    assert [t["grade"]["status"] for c in old["cases"] for t in c["runs"]] == [
        t["grade"]["status"] for c in new["cases"] for t in c["runs"]]
