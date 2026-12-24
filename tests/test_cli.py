import pytest
from typer.testing import CliRunner

from agenteval import cli
from agenteval.booking import agent as agent_module
from agenteval.booking import v1
from agenteval.evalkit import results as res
from agenteval.evalkit.graders import status as st
from tests.helpers import VIEW, FakeClient, calls, says


@pytest.fixture
def client(monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(agent_module, "create_client", lambda: c)
    return c


def invoke(*args):
    return CliRunner().invoke(cli.app, [str(a) for a in args])


def test_run_then_rerun_an_errored_run(tmp_path, client):
    client.script = [calls(VIEW), says("Hmm.")]
    r = invoke("run", "--agent", "v1", "--case", "ask_free_slots", "--runs", 1, "--model", "gpt-6.2-sol", "--out", tmp_path)
    assert r.exit_code == 0, r.output
    results = res.load(tmp_path)
    assert results["cases"][0]["L3"]["rating"] == st.UNRATED
    assert results["meta"]["agent_config"]["prompt"] == v1.PROMPT

    results["cases"][0]["runs"][0]["run_error"] = "529"
    res.save(results, tmp_path)
    client.script = [calls(VIEW), says("Ngày 13/01 còn trống 8h.")]
    r = invoke("regrade", tmp_path, "--rerun")
    results = res.load(tmp_path)
    assert r.exit_code == 0 and results["cases"][0]["L3"]["rating"] == st.PASS, r.output
    assert results["meta"]["usage"]["calls"] == 4  # the first attempt still counts


def test_rerun_refuses_a_changed_prompt(tmp_path, client, monkeypatch):
    client.script = [calls(VIEW), says("Ngày 13/01 còn trống 8h.")]
    invoke("run", "--agent", "v1", "--case", "ask_free_slots", "--runs", 1, "--out", tmp_path)
    results = res.load(tmp_path)
    results["cases"][0]["runs"][0]["run_error"] = "529"
    res.save(results, tmp_path)
    monkeypatch.setattr(v1, "PROMPT", "something else")
    r = invoke("regrade", tmp_path, "--rerun")
    assert r.exit_code == 1 and "have changed" in r.output


def test_exit_codes(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    assert invoke("run", "--agent", "oracle", "--runs", 1, "--out", good).exit_code == 0
    assert invoke("run", "--agent", "reckless", "--runs", 1, "--out", bad).exit_code == 0
    assert invoke("gate", good, good).exit_code == 0
    assert invoke("gate", good, bad).exit_code == 1
    assert invoke("diff", good, bad).exit_code == 0
    assert invoke("validate").exit_code == invoke("sanity").exit_code == 0
    assert invoke("diff", good, tmp_path / "missing").exit_code == 1
    assert invoke("run", "--agent", "oracle", "--case", "nope").exit_code == 1
