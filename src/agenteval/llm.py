"""The OpenAI Responses API, shared by the example agents and the AI that reads replies."""
from __future__ import annotations

import openai

from agenteval.core.errors import ConfigurationError, InfrastructureError

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_EFFORT = "medium"
MAX_OUTPUT_TOKENS = 16000


def create_client() -> openai.OpenAI:
    """Reads OPENAI_API_KEY. The SDK retries transient errors by itself."""
    try:
        return openai.OpenAI(timeout=90, max_retries=4)
    except openai.OpenAIError as e:  # raised at once when there is no key
        raise ConfigurationError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.") from e


def new_usage() -> dict[str, int]:
    return {"calls": 0, "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0}


def respond(client, usage: dict[str, int], model: str, effort: str, instructions: str, input: list, **more):
    """One call. Adds its tokens to `usage`. InfrastructureError: try again. ConfigurationError: stop."""
    try:
        r = client.responses.create(
            model=model, instructions=instructions, input=input, reasoning={"effort": effort},
            max_output_tokens=MAX_OUTPUT_TOKENS, store=False, **more)  # nothing is kept by the Responses API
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
    _count(usage, r.usage)
    if r.status != "completed":
        # Cut off or failed: not behaviour we can grade. There is no fallback model on purpose,
        # because the agents being compared must be answered by the same model.
        raise InfrastructureError(f"The LLM response is {r.status}: {r.error or r.incomplete_details}")
    return r


def _count(total: dict[str, int], usage) -> None:
    total["calls"] += 1
    if usage is None:
        return
    total["input_tokens"] += usage.input_tokens
    total["cached_tokens"] += usage.input_tokens_details.cached_tokens or 0
    total["cache_write_tokens"] += usage.input_tokens_details.cache_write_tokens or 0
    total["output_tokens"] += usage.output_tokens


def final_text(r) -> str:
    messages = [item for item in r.output if item.type == "message"]
    final = [m for m in messages if getattr(m, "phase", None) != "commentary"] or messages
    parts = [p for m in final for p in m.content]
    if any(p.type == "refusal" for p in parts):
        raise InfrastructureError("The LLM refused to answer")
    return "\n".join(p.text for p in parts if p.type == "output_text").strip()
