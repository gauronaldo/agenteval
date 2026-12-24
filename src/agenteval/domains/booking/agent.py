"""The booking agents: the shared LLM loop with v1's or v2's prompt and tools."""
from types import ModuleType

from agenteval.domains.booking.environment import BookingEnvironment
from agenteval.domains.llm import LLMAgent


class BookingAgent(LLMAgent):
    def __init__(self, version: ModuleType, client, *model_and_effort: str):
        super().__init__(client, *model_and_effort)
        self.version = version

    def start(self, env: BookingEnvironment) -> None:
        self.version.setup(env)
        self.begin(f"{self.version.PROMPT}\nThe current time is {env.clock.describe()}.\n"
                   f"You are talking to this customer: {env.customer}.", self.version.create_tools(env), env)
