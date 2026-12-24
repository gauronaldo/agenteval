"""The LLM loop shared by all example agents. They differ only in prompt and tools."""
from __future__ import annotations

import json

from agenteval.core.errors import InfrastructureError
from agenteval.domains.tools import Tool, call_tool
from agenteval.llm import DEFAULT_EFFORT, DEFAULT_MODEL, final_text, new_usage, respond

MAX_CALLS_PER_TURN = 10


class LLMAgent:
    def __init__(self, client, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT):
        self.client, self.model, self.effort = client, model, effort
        self.usage = new_usage()

    def begin(self, instructions: str, tools: list[Tool], env) -> None:
        """`env` receives the calls whose input was malformed; see call_tool."""
        self.instructions, self.tools, self.env = instructions, tools, env
        self.history: list = []

    def send(self, message: str) -> str:
        self.history.append({"role": "user", "content": message})
        for _ in range(MAX_CALLS_PER_TURN):
            r = respond(self.client, self.usage, self.model, self.effort, self.instructions, self.history,
                        tools=[t.schema() for t in self.tools],
                        # Nothing is stored by the API, so reasoning has to travel with the history.
                        include=["reasoning.encrypted_content"])
            self.history += r.output  # includes reasoning items, which must be sent back with tool results
            tool_calls = [item for item in r.output if item.type == "function_call"]
            if not tool_calls:
                return final_text(r)
            self.history += [self._run_tool(c) for c in tool_calls]
        raise InfrastructureError(f"The agent made more than {MAX_CALLS_PER_TURN} LLM calls in one turn")

    def _run_tool(self, call) -> dict:
        try:
            args = json.loads(call.arguments)
        except json.JSONDecodeError:
            args = call.arguments  # call_tool reports anything that is not an object as invalid input
        out = call_tool(self.tools, self.env, call.name, args)
        return {"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(out, ensure_ascii=False)}
