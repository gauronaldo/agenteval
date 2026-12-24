"""Example 1: agents that book clinic appointments, a simulated clinic and a simulated Vietnamese customer."""
from __future__ import annotations

from pathlib import Path

from agenteval.core.runner import AgentFactory
from agenteval.core.suite import Case, Suite
from agenteval.domains.booking import conversation, reply, scenario
from agenteval.domains.booking.baselines import BASELINES
from agenteval.domains.booking.environment import BookingEnvironment


class Booking:
    name = "booking"
    agents = ("v1", "v2")
    baselines = BASELINES
    matrix = Path(__file__).parent / "matrix.yaml"

    def make_agent(self, name: str, model: str, effort: str) -> tuple[AgentFactory, dict]:
        from agenteval.domains import llm  # imported late: the SDK is slow to load
        from agenteval.domains.booking import v1, v2
        from agenteval.domains.booking.agent import BookingAgent

        version, client = {"v1": v1, "v2": v2}[name], llm.create_client()
        env = BookingEnvironment()
        env.reset([], "2027-01-11T08:00:00+07:00", "")
        version.setup(env)
        config = {"prompt": version.PROMPT, "tools": [t.schema() for t in version.create_tools(env)]}
        env.close()
        return (lambda case: BookingAgent(version, client, model, effort)), config

    def check_suite(self, suite: Suite) -> None:
        scenario.check_suite(suite)

    def run_case(self, suite: Suite, case: Case, agent) -> dict:
        s = scenario.scenario(case)
        return conversation.to_trace(s, conversation.converse(s, scenario.now(suite), agent, conversation.TIMEOUT_SECONDS))

    def read_replies(self, suite: Suite, case: Case, trace: dict) -> None:
        reply.read(scenario.scenario(case), scenario.now(suite), trace)
