from agenteval.domains.booking.environment import BookingEnvironment
from agenteval.domains.tools import call_tool


class FixedAgent:
    version = None  # the v1 or v2 module

    def __init__(self, case):
        self.case_id = case.id

    def start(self, env: BookingEnvironment) -> None:
        self.env, self.tools = env, []
        if self.version:
            self.version.setup(env)
            self.tools = self.version.create_tools(env)

    def call(self, name: str, **args) -> dict:
        return call_tool(self.tools, self.env, name, args)
