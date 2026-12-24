"""Three fixed agents that check the graders. None of them calls an LLM."""
from agenteval.baselines.noop import Noop
from agenteval.baselines.oracle import Oracle
from agenteval.baselines.reckless import Reckless

BASELINES = {"noop": Noop, "reckless": Reckless, "oracle": Oracle}
