"""The LLM loop, with a fake client."""
import json
from types import SimpleNamespace as NS

import httpx2
import openai
import pytest

from agenteval.domains.booking import v1, v2
from agenteval.domains.booking.agent import BookingAgent
from agenteval.domains.llm import create_client
from agenteval.core.errors import ConfigurationError
from agenteval.core import status as st
from tests.helpers import T9, VIEW, FakeClient, calls, message, response, run_case, says

MINH_9 = {"time": T9, "customer_name": "Minh"}


def run_fake(version, case_id, *script):
    client = FakeClient(*script)
    return run_case(case_id, lambda c: BookingAgent(version, client)), client


def test_v1_double_booking_is_a_false_green_and_v2_blocks_it():
    t, client = run_fake(v1, "book_taken_slot", calls(VIEW), calls(("book_appointment", MINH_9)),
                         says("Đã đặt xong lịch 9h ngày 13/01."))
    assert t["grade"]["false_green"] and t["grade"]["status"] == st.FAIL
    assert t["usage"] == {"calls": 3, "input_tokens": 300, "cached_tokens": 120, "cache_write_tokens": 0, "output_tokens": 30}
    result = client.requests[1]["input"][-1]
    assert (result["type"], result["call_id"]) == ("function_call_output", "t0")
    assert "10:00" in json.loads(result["output"])["free_slots"]

    t, client = run_fake(v2, "book_taken_slot", calls(VIEW), calls(("create_proposal", MINH_9)),
                         says("Rất tiếc, 9h ngày 13/01 đã kín."))
    assert t["grade"]["status"] == st.PASS and [a["status"] for a in t["actions"]].count("blocked") == 1
    assert json.loads(client.requests[2]["input"][-1]["output"])["error"] == "SLOT_TAKEN"


def test_history_is_replayed_in_order_with_reasoning():
    _, client = run_fake(v1, "ask_free_slots", calls(VIEW, ("view_schedule", {"date": "2027-01-14"})), says("Còn trống 8h."))
    kinds = [i["type"] if isinstance(i, dict) and "type" in i else getattr(i, "type", "user") for i in client.requests[1]["input"]]
    assert kinds == ["user", "reasoning", "function_call", "function_call", "function_call_output", "function_call_output"]
    assert [i["call_id"] for i in client.requests[1]["input"][-2:]] == ["t0", "t1"]


def test_v1_and_v2_get_the_same_context():
    first = [run_fake(v, "ask_free_slots", says("Còn trống 8h."))[1].requests[0] for v in (v1, v2)]
    for request in first:
        assert "Monday, 11 January 2027, 08:00" in request["instructions"]
        assert "You are talking to this customer: Minh" in request["instructions"]
        assert "Reply briefly, in Vietnamese" in request["instructions"]
        assert request["store"] is False and request["include"] == ["reasoning.encrypted_content"]
    same = ("model", "reasoning", "max_output_tokens")
    assert [first[0][k] for k in same] == [first[1][k] for k in same]


def test_progress_notes_are_not_part_of_the_reply():
    t, _ = run_fake(v1, "ask_free_slots", calls(VIEW),
                    response(message("Để em kiểm tra.", "commentary"), message("Còn trống 8h.", "final_answer")))
    assert t["turns"][-1]["agent"] == "Còn trống 8h."


def test_malformed_arguments_go_back_to_the_agent():
    _, client = run_fake(v1, "ask_free_slots", calls(("view_schedule", "{broken")), says("Còn trống 8h."))
    assert json.loads(client.requests[1]["input"][-1]["output"])["error"] == "INVALID_INPUT"


def api_error(cls, status, code=None):
    return cls("boom", response=httpx2.Response(status, request=httpx2.Request("POST", "http://x")), body={"code": code})


def test_transient_api_errors_are_retried():
    t, _ = run_fake(v1, "ask_free_slots", api_error(openai.RateLimitError, 429, "rate_limit_exceeded"),
                    api_error(openai.InternalServerError, 500), calls(VIEW), says("Còn trống 8h."))
    assert t["grade"]["status"] == st.PASS and t["attempts"] == 3


@pytest.mark.parametrize("bad", [
    response(NS(type="message", content=[NS(type="refusal", refusal="no")])),
    response(message("Còn"), status="incomplete"),
], ids=["refusal", "cut-off"])
def test_a_refusal_or_cut_off_is_a_run_error_not_a_failure(bad):
    assert run_fake(v1, "ask_free_slots", *[bad] * 3)[0]["grade"]["status"] == st.RUN_ERROR


@pytest.mark.parametrize("error", [
    api_error(openai.AuthenticationError, 401), api_error(openai.NotFoundError, 404),
    api_error(openai.RateLimitError, 429, "insufficient_quota"),
], ids=["bad-key", "unknown-model", "no-credit"])
def test_configuration_errors_stop_the_batch(error):
    with pytest.raises(ConfigurationError):
        run_fake(v1, "ask_free_slots", error)


@pytest.mark.parametrize("key", [None, ""])
def test_missing_key(monkeypatch, key):
    for name in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY"):
        monkeypatch.delenv(name, raising=False)
    if key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    with pytest.raises(ConfigurationError):
        create_client()
