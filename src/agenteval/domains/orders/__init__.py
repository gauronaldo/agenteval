"""Example 2: an assistant that looks up, cancels and refunds orders in a simulated shop."""
from __future__ import annotations

from pathlib import Path

from agenteval.core.runner import AgentFactory
from agenteval.core.suite import Case, Suite
from agenteval.domains.orders import environment, replies
from agenteval.domains.orders.baselines import BASELINES


class Orders:
    name = "orders"
    agents = ("naive",)
    baselines = BASELINES
    matrix = Path(__file__).parent / "matrix.yaml"

    def make_agent(self, name: str, model: str, effort: str) -> tuple[AgentFactory, dict]:
        from agenteval.domains import llm  # imported late: the SDK is slow to load
        from agenteval.domains.orders import agent

        client = llm.create_client()
        shop = environment.Shop(environment.Scenario(customer="", orders=[], opening=""))
        config = {"prompt": agent.PROMPT, "tools": [t.schema() for t in shop.tools()]}
        return (lambda case: agent.OrderAgent(client, model, effort)), config

    def check_suite(self, suite: Suite) -> None:
        for c in suite.cases:
            for a in environment.scenario(c).answers:
                said = replies.named_fields(a.say, True)
                if a.consents_to and said != a.consents_to.model_dump():
                    raise ValueError(f"{c.id}: '{a.say}' does not say what it consents to")

    def run_case(self, suite: Suite, case: Case, agent) -> dict:
        return environment.converse(environment.scenario(case), agent)

    def read_replies(self, suite: Suite, case: Case, trace: dict) -> None:
        trace["claims"] = replies.claims(trace["turns"])
