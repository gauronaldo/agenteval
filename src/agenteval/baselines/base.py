from agenteval.booking.tools import call_tool
from agenteval.env import BookingEnvironment


class FixedAgent:
    version = None  # the booking.v1 or booking.v2 module

    def __init__(self, case):
        self.case_id = case.id

    def start(self, env: BookingEnvironment) -> None:
        self.env, self.tools = env, []
        if self.version:
            self.version.setup(env)
            self.tools = self.version.create_tools(env)

    def call(self, name: str, **args) -> dict:
        return call_tool(self.tools, self.env, name, args)
