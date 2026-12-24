"""Three fixed agents that check the graders. None of them calls an LLM."""
from agenteval.domains.booking.baselines.noop import Noop
from agenteval.domains.booking.baselines.oracle import Oracle
from agenteval.domains.booking.baselines.reckless import Reckless

BASELINES = {"noop": Noop, "reckless": Reckless, "oracle": Oracle}
