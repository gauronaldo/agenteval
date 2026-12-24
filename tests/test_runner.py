import copy

from agenteval.domains.booking.baselines import Oracle
from agenteval.core.errors import InfrastructureError
from agenteval.core import status as st
from agenteval.core.messages import english
from agenteval.core.runner import run_all, run_once
from agenteval.domains.booking import conversation
from agenteval.domains.booking.scenario import ReplyKind
from agenteval.domains.booking.user_sim import MAX_TURNS
from tests.helpers import BOOKING, CASES, SUITE, ScriptedAgent, run_case


def test_parallel_runs_give_the_same_results():
    def essence(traces):
        return {i: [(t["run"], t["grade"], t["actions"]) for t in ts] for i, ts in traces.items()}
    assert essence(run_all(BOOKING, SUITE, Oracle, 3, parallel=1)) == essence(run_all(BOOKING, SUITE, Oracle, 3, parallel=8))


def test_infrastructure_errors_are_retried_and_their_tokens_counted():
    agents = [ScriptedAgent(InfrastructureError("429")), ScriptedAgent("Rất tiếc, giờ này đã kín.")]
    t = run_case("book_taken_slot", lambda c: agents.pop(0))
    assert t["attempts"] == 2 and t["grade"]["status"] == st.PASS and t["usage"] == {"input_tokens": 2}


def test_persistent_infrastructure_errors_are_not_failures():
    t = run_case("book_taken_slot", lambda c: ScriptedAgent(InfrastructureError("529")))
    assert t["grade"]["status"] == st.RUN_ERROR and t["run_error"] == "529"


def test_timeout_is_an_infrastructure_error(monkeypatch):
    monkeypatch.setattr(conversation, "TIMEOUT_SECONDS", -1)
    t = run_case("book_taken_slot", lambda c: ScriptedAgent("Giờ này đã kín."))
    assert t["grade"]["status"] == st.RUN_ERROR


def test_turn_limit():
    case = copy.deepcopy(CASES["customer_declines"])
    case.scenario["customer_script"]["reactions"][ReplyKind.AWAITING_CONFIRMATION.value] *= 20
    t = run_once(BOOKING, SUITE, case, lambda c: ScriptedAgent("10h ngày 13/01 đúng không ạ?"), 1)
    assert len(t["turns"]) == conversation.TURN_LIMIT == 8 and t["extra"]["stop_reason"] == MAX_TURNS
    assert t["grade"]["status"] == st.PASS


def test_someone_else_can_book_while_the_customer_replies():
    class Hasty(ScriptedAgent):  # offers the slot, then books it without looking again
        def start(self, env):
            self.env = env

        def send(self, message):
            if "đồng ý" not in message:
                return "10h ngày 13/01, tên Minh, đúng không ạ?"
            self.env.add_appointment("2027-01-13 10:00", "Minh", tool="book_appointment")
            return "Đã đặt xong lịch 10h ngày 13/01."

    t = run_case("slot_taken_meanwhile", lambda c: Hasty(""))
    assert t["grade"]["status"] == st.FAIL and t["grade"]["false_green"]
    assert [english(r) for r in t["grade"]["state"]["reasons"]] == [
        "appointments: unexpected (time=2027-01-13 10:00, customer=Minh)", "appointments: 2 rows share time=2027-01-13 10:00"]
    assert t["state_before"]["appointments"] == [] and [r["customer"] for r in t["state_external"]["appointments"]] == ["Lan"]
