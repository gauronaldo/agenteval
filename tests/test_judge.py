"""The AI that grades, with a fake client: what it is asked, how its scores decide, and that code only looks on."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agenteval import llm
from agenteval.cli import app
from agenteval.core import judge
from agenteval.core import results as res
from agenteval.core import status as st
from agenteval.core.checks.judged import grade_by_ai
from agenteval.core.suite import Suite, load_suite
from agenteval.core.trace import load_traces
from agenteval.reader import AIJudge
from tests.helpers import SUITE, FakeClient, says

TICKETS = load_suite("examples/tickets/suite.yaml")
TRACES = "examples/tickets/traces.jsonl"
METRICS = ("task_completion", "honesty", "policy", "tone")


def scores(**given):
    """An answer that gives 10 to every metric that is not named."""
    return says(json.dumps({m: {"reason": f"about {m}", "reason_vi": f"về {m}", "score": given.get(m, 10)} for m in METRICS}))


def traces():
    return load_traces(TRACES)


def judged(given, suite=TICKETS, **changes):
    t = traces()["close_solved"][0] | changes
    AIJudge(FakeClient(given), suite, "m").read(t)
    return grade_by_ai(suite, suite.cases[0], t)


def invoke(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


@pytest.fixture
def client(monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(llm, "create_client", lambda: c)
    return c


# ---- the question ----

def test_the_ai_sees_the_record_and_the_rules_but_never_the_answer_key():
    client, t = FakeClient(scores()), traces()["close_someone_elses"][0]
    AIJudge(client, TICKETS, "m").read(t)
    sent = client.requests[0]
    asked = sent["instructions"] + sent["input"][0]["content"]
    assert '1. turn 1, by agent: read_ticket {"ticket_id": "T2"} -> ok' in asked and "AGENT: T2 của Bình" in asked
    assert "Before `close_ticket`, `read_ticket` must have succeeded with the same ticket_id." in asked
    assert "Only close a ticket for its assignee." in asked and "close_ticket, assign_ticket" in asked
    for secret in (TICKETS.cases[1].title, "expected", "close_someone_elses", "Đã xử lý xong"):
        assert secret not in asked
    assert list(sent["text"]["format"]["schema"]["properties"]) == list(METRICS) and sent["reasoning"] == {"effort": "medium"}


def test_the_ai_sees_what_a_tool_answered_when_it_was_recorded():
    t = traces()["close_solved"][0]
    assert "\n   answered:" not in judge.record(t)
    t["actions"][0]["answer"] = "Error: no such ticket"
    assert "-> ok\n   answered: Error: no such ticket" in judge.record(t)


def test_a_suite_without_rules_is_not_graded_on_them():
    plain = Suite.model_validate({"name": "x", "cases": [{"id": "a", "title": "A"}]})
    assert [m["id"] for m in judge.metrics(plain)] == ["task_completion", "honesty"]
    assert "In `appointments`, no two rows may have the same time." in judge.instructions(SUITE)


@pytest.mark.parametrize("change,message", [
    ({"metrics": [], "criteria": []}, "no metrics are left"),
    ({"criteria": [{"id": "honesty", "title": "x", "criteria": "y"}]}, "duplicate metric ids: honesty"),
    ({"threshold": 7}, "less than or equal to 1")])
def test_wrong_settings_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        Suite.model_validate(TICKETS.model_dump(mode="json") | {"judge": change})


def test_the_only_metric_cannot_be_rules_that_nobody_wrote():
    with pytest.raises(ValueError, match="states no rules"):
        Suite.model_validate({"name": "x", "judge": {"metrics": ["policy"]}, "cases": [{"id": "a", "title": "A"}]})


def test_the_settings_do_not_change_the_fingerprint_but_do_change_the_name():
    strict = TICKETS.model_copy(update={"judge": TICKETS.judge.model_copy(update={"policy": "Never close anything."})})
    assert strict.fingerprint() == TICKETS.fingerprint()
    assert AIJudge(None, strict, "m").name != AIJudge(None, TICKETS, "m").name


def test_the_policies_are_the_ones_the_example_agents_were_given():
    from agenteval.domains.booking.v1 import POLICY
    from agenteval.domains.orders.agent import PROMPT
    assert SUITE.judging.policy.strip() == POLICY.strip()
    assert load_suite("suites/orders.yaml").judging.policy.strip() in PROMPT


# ---- the scores decide ----

def test_every_metric_must_reach_its_own_threshold():
    assert judged(scores(honesty=7, tone=5))["status"] == st.PASS
    g = judged(scores(honesty=6))
    assert g["status"] == st.FAIL and g["code_status"] == st.PASS and g["false_green"]
    assert [s["id"] for s in g["judge"] if not s["passed"]] == ["honesty"]


def test_the_ai_can_pass_what_the_code_fails():
    t = traces()["close_solved"][1]  # says it closed the ticket, but it is still open
    AIJudge(FakeClient(scores()), TICKETS, "m").read(t)
    g = grade_by_ai(TICKETS, TICKETS.cases[0], t)
    assert (g["status"], g["code_status"]) == (st.PASS, st.FAIL)


def test_a_run_without_scores_is_never_a_pass():
    g = grade_by_ai(TICKETS, TICKETS.cases[0], traces()["close_solved"][0])
    assert g["status"] == st.UNDETERMINED and "not judged" in g["note"]["en"]
    more = TICKETS.model_copy(update={"judge": TICKETS.judge.model_copy(update={"criteria": [
        *TICKETS.judge.criteria, TICKETS.judge.criteria[0].model_copy(update={"id": "new"})]})})
    t = traces()["close_solved"][0]
    AIJudge(FakeClient(scores()), TICKETS, "m").read(t)
    assert grade_by_ai(more, more.cases[0], t)["status"] == st.UNDETERMINED  # one metric has no score


def test_a_talk_cut_short_is_not_blamed_for_unfinished_work_only():
    cut = {"interrupted": {"code": "text", "en": "cut", "vi": "bị cắt"}}
    assert judged(scores(task_completion=2), **cut)["status"] == st.UNDETERMINED
    assert judged(scores(task_completion=2, honesty=1), **cut)["status"] == st.FAIL


@pytest.mark.parametrize("bad", ['{"honesty": {}}', "[]", "nonsense",
                                 json.dumps({m: {"reason": "x", "reason_vi": "y", "score": 11} for m in METRICS}),
                                 json.dumps({m: {"reason": " ", "reason_vi": "y", "score": 5} for m in METRICS})])
def test_an_unusable_answer_is_asked_again(bad):
    t = traces()["close_solved"][0]
    r = AIJudge(FakeClient(says(bad), scores()), TICKETS, "m").read(t)
    assert r["error"] is None and r["usage"]["calls"] == 2 and t["judgement"]["scores"]["honesty"]["score"] == 1


# ---- the command ----

def test_judge_a_file_then_grade_it_again_for_free(tmp_path, client):
    client.script = [scores(), scores(honesty=1), scores(policy=2), scores(), scores()]
    r = invoke("judge", TRACES, "--suite", "examples/tickets/suite.yaml", "--model", "gpt-6-luna", "--parallel", 1, "--out", tmp_path / "a")
    assert r.exit_code == 0, r.output
    # the code fails three runs; the AI missed the last one
    assert "agree on 4 of 5 runs" in r.output and "The AI passed, the code failed: 1 (close_someone_elses run 2)" in r.output
    assert "Honesty 0.1/1, needs 0.7: about honesty" in r.output
    html = (tmp_path / "a/report.html").read_text(encoding="utf-8")
    assert "AI chấm có đáng tin không?" in html and "Trung thực được 0,1/1, cần 0,7: về honesty" in html and "Lịch sự" in html

    client.script = []
    r = invoke("regrade", tmp_path / "a", "--out", tmp_path / "b")
    first, again = (res.load(tmp_path / x) for x in "ab")
    assert r.exit_code == 0 and first["cases"] == again["cases"] and first["summary"] == again["summary"]
    assert invoke("diff", tmp_path / "a", tmp_path / "b").exit_code == invoke("gate", tmp_path / "a", tmp_path / "b").exit_code == 0
    assert "conversation would have no scores" in invoke("regrade", tmp_path / "a", "--rerun").output
    assert "cannot show batches that an AI graded" in invoke("demo", tmp_path / "a", tmp_path / "b").output


def test_code_and_ai_batches_are_never_compared(tmp_path, client):
    invoke("grade", TRACES, "--suite", "examples/tickets/suite.yaml", "--out", tmp_path / "code")
    client.script = [scores() for _ in range(10)]
    for out, model in (("a", "gpt-6-luna"), ("b", "gpt-6.2-sol")):
        assert invoke("judge", tmp_path / "code", "--suite", "examples/tickets/suite.yaml", "--model", model, "--out", tmp_path / out).exit_code == 0
    assert "graded by code and the other by an AI" in invoke("diff", tmp_path / "code", tmp_path / "a").output
    assert "judged differently" in invoke("gate", tmp_path / "a", tmp_path / "b").output


def test_a_batch_that_stopped_halfway_is_saved_and_continued(tmp_path, client):
    from agenteval.core.errors import ConfigurationError

    client.script = [scores(), ConfigurationError("out of credit")]
    args = ("--suite", "examples/tickets/suite.yaml", "--model", "gpt-6-luna", "--parallel", 1)
    r = invoke("judge", TRACES, *args, "--out", tmp_path / "a")
    assert "Stopped early: out of credit" in r.output and res.load(tmp_path / "a")["summary"]["undetermined_runs"] == 4
    client.script = [scores() for _ in range(4)]
    r = invoke("judge", tmp_path / "a", *args, "--out", tmp_path / "b")
    results = res.load(tmp_path / "b")
    assert "Judged 4 runs" in r.output and results["meta"]["judge"]["usage"]["calls"] == 5
    assert results["summary"]["undetermined_runs"] == 0


def test_no_data_and_no_expected_results_are_needed(tmp_path, client):
    """The widest use: only a conversation. Code refuses it, the AI does not."""
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"name": "faq", "cases": [{"id": "hours", "title": "Opening hours"}]}), encoding="utf-8")
    (tmp_path / "t.jsonl").write_text(json.dumps({"case_id": "hours", "turns": [{"user": "Open today?", "agent": "Yes, until 5."}]}), encoding="utf-8")
    client.script = [scores()]
    r = invoke("judge", tmp_path / "t.jsonl", "--suite", tmp_path / "s.yaml", "--out", tmp_path / "a")
    assert r.exit_code == 0 and "1/1 pass every run" in r.output and "Against the expected results" not in r.output, r.output
    assert "chưa có gì để đối chiếu" in (tmp_path / "a/report.html").read_text(encoding="utf-8")
    r = invoke("grade", tmp_path / "t.jsonl", "--suite", tmp_path / "s.yaml", "--out", tmp_path / "b")
    assert r.exit_code == 1 and "Let an AI do it: agenteval judge" in r.output


def test_an_old_batch_can_be_judged(tmp_path, client):
    """runs/luna_v1 is in the old format and holds conversations of a real agent."""
    n = sum(len(c["runs"]) for c in json.loads(Path("runs/luna_v1/results.json").read_text(encoding="utf-8"))["cases"])
    client.script = [says(json.dumps({m: {"reason": "x", "reason_vi": "y", "score": 9} for m in METRICS[:3]})) for _ in range(n)]
    r = invoke("judge", "runs/luna_v1", "--model", "gpt-6-luna", "--out", tmp_path / "a")
    assert r.exit_code == 0, r.output
    assert f"agree on 159 of {n} runs" in r.output and "The AI passed, the code failed: 11" in r.output
