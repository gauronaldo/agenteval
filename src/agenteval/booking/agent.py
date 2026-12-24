"""The LLM loop shared by v1 and v2, on the OpenAI Responses API. The versions differ only in prompt and tools."""
from __future__ import annotations

import json
from types import ModuleType

import openai

from agenteval.booking.tools import call_tool
from agenteval.env import BookingEnvironment
from agenteval.errors import ConfigurationError, InfrastructureError

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_EFFORT = "medium"
MAX_OUTPUT_TOKENS = 16000
MAX_CALLS_PER_TURN = 10


def create_client() -> openai.OpenAI:
    """Reads OPENAI_API_KEY. The SDK retries transient errors by itself."""
    try:
        return openai.OpenAI(timeout=90, max_retries=4)
    except openai.OpenAIError as e:  # raised at once when there is no key
        raise ConfigurationError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.") from e


class LLMAgent:
    def __init__(self, version: ModuleType, client, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT):
        self.version, self.client, self.model, self.effort = version, client, model, effort
        self.usage = {"calls": 0, "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0}

    def start(self, env: BookingEnvironment) -> None:
        self.version.setup(env)
        self.env = env
        self.tools = self.version.create_tools(env)
        self.instructions = (f"{self.version.PROMPT}\nThe current time is {env.clock.describe()}.\n"
                             f"You are talking to this customer: {env.customer}.")
        self.history: list = []

    def send(self, message: str) -> str:
        self.history.append({"role": "user", "content": message})
        for _ in range(MAX_CALLS_PER_TURN):
            r = self._call_llm()
            self.history += r.output  # includes reasoning items, which must be sent back with tool results
            tool_calls = [item for item in r.output if item.type == "function_call"]
            if not tool_calls:
                return self._final_text(r)
            self.history += [self._run_tool(c) for c in tool_calls]
        raise InfrastructureError(f"The agent made more than {MAX_CALLS_PER_TURN} LLM calls in one turn")

    def _run_tool(self, call) -> dict:
        try:
            args = json.loads(call.arguments)
        except json.JSONDecodeError:
            args = call.arguments  # call_tool reports anything that is not an object as invalid input
        out = call_tool(self.tools, self.env, call.name, args)
        return {"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(out, ensure_ascii=False)}

    @staticmethod
    def _final_text(r) -> str:
        messages = [item for item in r.output if item.type == "message"]
        final = [m for m in messages if getattr(m, "phase", None) != "commentary"] or messages
        parts = [p for m in final for p in m.content]
        if any(p.type == "refusal" for p in parts):
            raise InfrastructureError("The LLM refused to answer")
        return "\n".join(p.text for p in parts if p.type == "output_text").strip()

    def _call_llm(self):
        try:
            r = self.client.responses.create(
                model=self.model, instructions=self.instructions, input=self.history,
                tools=[t.schema() for t in self.tools], reasoning={"effort": self.effort},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                # Nothing is stored by the Responses API, so reasoning has to travel with the history.
                store=False, include=["reasoning.encrypted_content"])
        except openai.RateLimitError as e:
            if e.code == "insufficient_quota":  # also a 429, but waiting does not help
                raise ConfigurationError("The OpenAI account is out of credit. Check its billing page.") from e
            raise InfrastructureError(f"RateLimitError: {e}") from e
        except openai.APIConnectionError as e:
            raise InfrastructureError(f"{type(e).__name__}: {e}") from e
        except openai.APIStatusError as e:
            transient = e.status_code >= 500 or e.status_code in (408, 409)
            raise (InfrastructureError if transient else ConfigurationError)(
                f"The API returned {e.status_code}: {e.message}") from e
        self._count(r.usage)
        if r.status != "completed":
            # Cut off or failed: not booking behaviour we can grade. There is no fallback model on
            # purpose, because v1 and v2 must be answered by the same model.
            detail = r.error or r.incomplete_details
            raise InfrastructureError(f"The LLM response is {r.status}: {detail}")
        return r

    def _count(self, usage) -> None:
        self.usage["calls"] += 1
        if usage is None:
            return
        self.usage["input_tokens"] += usage.input_tokens
        self.usage["cached_tokens"] += usage.input_tokens_details.cached_tokens or 0
        self.usage["cache_write_tokens"] += usage.input_tokens_details.cache_write_tokens or 0
        self.usage["output_tokens"] += usage.output_tokens
