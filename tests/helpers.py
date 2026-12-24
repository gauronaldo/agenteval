"""Shared test helpers: a tool desk, a hand-written trace, scripted agents and a fake LLM client."""
import json
from types import SimpleNamespace as NS

from agenteval.domains.tools import call_tool
from agenteval.domains.booking.environment import Appointment, BookingEnvironment
from agenteval.core import results as res
from agenteval.core.runner import run_all, run_once
from agenteval.core.suite import load_suite
from agenteval.core.trace import check_trace
from agenteval.domains import DOMAINS
from agenteval.domains.booking.conversation import to_trace
from agenteval.domains.booking.scenario import scenario
from agenteval.domains.booking.user_sim import SimulatedCustomer

BOOKING = DOMAINS["booking"]
SUITE = load_suite("suites/booking.yaml")
CASES = {c.id: c for c in SUITE.cases}
NOW = SUITE.scenario["now"]
T9, T10, T11 = (f"2027-01-13 {h}:00" for h in ("09", "10", "11"))
LAN_9 = Appointment(T9, "Lan")


class Desk:
    """A reset environment with one version's tools."""

    def __init__(self, version, initial=(LAN_9,), customer="Minh", db=":memory:"):
        self.env = BookingEnvironment(db)
        self.env.reset(list(initial), NOW, customer)
        version.setup(self.env)
        self.tools = version.create_tools(self.env)
        self.env.record_message("R1")

    def __call__(self, tool, **args):
        return call_tool(self.tools, self.env, tool, args)

    def consent(self, time, customer="Minh"):
        self.env.record_consent([Appointment(time, customer)])

    @property
    def last_event(self):
        return self.env.events()[-1]


def run_case(case_id, make_agent, run=1):
    return run_once(BOOKING, SUITE, CASES[case_id], make_agent, run)


def make_trace(case_id, events, after, replies, changed):
    """A graded-ready trace whose customer lines match what the simulated customer would really say."""
    s = scenario(CASES[case_id])
    customer = SimulatedCustomer(s.customer_script)
    line, turns = customer.opening(), []
    for reply, db_changed in zip(replies, changed, strict=True):
        turns.append({"customer": line.text, "request_id": line.request_id, "consent": bool(line.consents_to),
                      "agent": reply, "db_changed": db_changed})
        line = customer.react(reply) or line
    record = {"conversation": turns, "stop_reason": customer.stop_reason,
              "events": [{**e, "seq": i} for i, e in enumerate(events, 1)],
              "before": [a.model_dump() for a in s.initial_appointments], "after": after}
    trace = check_trace({"case_id": case_id, **to_trace(s, record)})
    BOOKING.read_replies(SUITE, CASES[case_id], trace)
    return trace


class ScriptedAgent:
    """Replies from a list, repeating the last item. Exceptions in the list are raised."""

    def __init__(self, *replies):
        self.replies, self.usage = list(replies), {"input_tokens": 1}

    def start(self, env): ...

    def send(self, message):
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r


def response(*output, status="completed"):
    usage = NS(input_tokens=100, output_tokens=10, input_tokens_details=NS(cached_tokens=40, cache_write_tokens=0))
    return NS(status=status, output=list(output), usage=usage, error=None, incomplete_details=None)


def message(text, phase=None):
    return NS(type="message", phase=phase, content=[NS(type="output_text", text=text)])


def says(text):
    return response(NS(type="reasoning"), message(text))


def calls(*tools):
    return response(NS(type="reasoning"), *(
        NS(type="function_call", call_id=f"t{i}", name=n, arguments=a if isinstance(a, str) else json.dumps(a))
        for i, (n, a) in enumerate(tools)))


VIEW = ("view_schedule", {"date": "2027-01-13"})


class FakeClient:
    """Stands in for openai.OpenAI(); makes no network calls."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.responses = self

    def create(self, **kw):
        self.requests.append({**kw, "input": list(kw["input"])})
        r = self.script.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def batch(agent, runs=3, domain=BOOKING, suite=SUITE):
    return res.summarize(suite, res.make_meta(suite, "x", runs), run_all(domain, suite, agent, runs))
