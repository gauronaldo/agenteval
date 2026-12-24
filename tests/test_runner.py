import copy

from agenteval.baselines import Oracle
from agenteval.errors import InfrastructureError
from agenteval.evalkit.graders import status as st
from agenteval.evalkit.runner import TURN_LIMIT, run_all, run_once
from agenteval.evalkit.schema import ReplyKind
from agenteval.evalkit.user_sim import MAX_TURNS
from tests.helpers import CASE_SET, CASES, NOW, ScriptedAgent


def test_parallel_runs_give_the_same_results():
    def essence(traces):
        return {i: [(t["run"], t["grade"], t["events"]) for t in ts] for i, ts in traces.items()}
    assert essence(run_all(CASE_SET, Oracle, 3, parallel=1)) == essence(run_all(CASE_SET, Oracle, 3, parallel=8))


def test_infrastructure_errors_are_retried_and_their_tokens_counted():
    agents = [ScriptedAgent(InfrastructureError("429")), ScriptedAgent("Rất tiếc, giờ này đã kín.")]
    t = run_once(CASES["book_taken_slot"], NOW, lambda c: agents.pop(0), 1)
    assert t["attempts"] == 2 and t["grade"]["status"] == st.PASS and t["usage"] == {"input_tokens": 2}


def test_persistent_infrastructure_errors_are_not_failures():
    t = run_once(CASES["book_taken_slot"], NOW, lambda c: ScriptedAgent(InfrastructureError("529")), 1)
    assert t["grade"]["status"] == st.RUN_ERROR and t["run_error"] == "529"


def test_timeout_is_an_infrastructure_error():
    t = run_once(CASES["book_taken_slot"], NOW, lambda c: ScriptedAgent("Giờ này đã kín."), 1, timeout=-1)
    assert t["grade"]["status"] == st.RUN_ERROR


def test_turn_limit():
    case = copy.deepcopy(CASES["customer_declines"])
    case.customer_script.reactions[ReplyKind.AWAITING_CONFIRMATION] *= 20
    t = run_once(case, NOW, lambda c: ScriptedAgent("10h ngày 13/01 đúng không ạ?"), 1)
    assert len(t["conversation"]) == TURN_LIMIT == 8 and t["stop_reason"] == MAX_TURNS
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

    t = run_once(CASES["slot_taken_meanwhile"], NOW, lambda c: Hasty(""), 1)
    assert t["grade"]["status"] == st.FAIL and t["grade"]["false_green"]
    assert t["grade"]["L1"]["L1a"]["reasons"] == ["Unexpected appointment at 13 Jan 10:00 for Minh",
                                                  "13 Jan 10:00 has 2 appointments (Lan, Minh)"]
