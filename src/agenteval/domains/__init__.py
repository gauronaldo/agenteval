"""The example domains. Core knows nothing about them; the command line looks them up here by suite name."""
from agenteval.core.runner import Domain
from agenteval.domains.booking import Booking
from agenteval.domains.orders import Orders

DOMAINS: dict[str, Domain] = {d.name: d for d in (Booking(), Orders())}
