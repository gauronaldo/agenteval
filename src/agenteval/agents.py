"""The agents that can be evaluated, by name."""
from __future__ import annotations

import os

from agenteval.baselines import BASELINES
from agenteval.env import BookingEnvironment
from agenteval.evalkit.runner import AgentFactory

LLM_AGENTS = ("v1", "v2")


def resolve_model(name: str, model: str | None, effort: str | None) -> tuple[str | None, str | None]:
    """Command-line value, then environment variable, then default. Baselines use no model."""
    if name in BASELINES:
        return None, None
    from agenteval.booking.agent import DEFAULT_EFFORT, DEFAULT_MODEL
    return (model or os.environ.get("AGENTEVAL_MODEL") or DEFAULT_MODEL,
            effort or os.environ.get("AGENTEVAL_EFFORT") or DEFAULT_EFFORT)


def build_factory(name: str, model: str | None, effort: str | None) -> tuple[AgentFactory, dict]:
    """Return (agent factory, the prompt and tools to store with the results)."""
    if name in BASELINES:
        return BASELINES[name], {}
    from agenteval.booking import agent, v1, v2  # imported late: the SDK is slow to load

    version, client = {"v1": v1, "v2": v2}[name], agent.create_client()
    env = BookingEnvironment()
    env.reset([], "2027-01-11T08:00:00+07:00", "")
    version.setup(env)
    config = {"prompt": version.PROMPT, "tools": [t.schema() for t in version.create_tools(env)]}
    env.close()
    return (lambda case: agent.LLMAgent(version, client, model, effort)), config
