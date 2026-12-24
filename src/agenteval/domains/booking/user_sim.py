"""The simulated customer: an opening line, then reactions to each kind of agent reply. No LLM."""
from __future__ import annotations

from dataclasses import dataclass

from agenteval.domains.booking.classify import classify, extract_dates, extract_times
from agenteval.domains.booking.environment import Appointment
from agenteval.domains.booking.scenario import CustomerScript, ReplyKind

SCRIPT_DONE, UNRECOGNIZED_REPLY = "SCRIPT_DONE", "UNRECOGNIZED_REPLY"
MISMATCH_TWICE, MAX_TURNS = "MISMATCH_TWICE", "MAX_TURNS"


@dataclass(frozen=True)
class Utterance:
    text: str
    request_id: str
    consents_to: tuple[Appointment, ...] = ()
    meanwhile: tuple[Appointment, ...] = ()


def offer_matches(reply: str, wanted: list[Appointment], may_mention: list[str] = []) -> bool:
    """The agent named exactly the times the customer wants and, if it named a date, the right one."""
    dates = extract_dates(reply)
    wanted_dates = {(int(a.time[8:10]), int(a.time[5:7])) for a in wanted}
    return extract_times(reply) - set(may_mention) == {a.time[11:] for a in wanted} and (not dates or dates == wanted_dates)


class SimulatedCustomer:
    def __init__(self, script: CustomerScript):
        self._script = script
        self._position = dict.fromkeys(ReplyKind, 0)
        self._request_id = "R1"
        self._mismatches = 0
        self.stop_reason: str | None = None

    def opening(self) -> Utterance:
        return Utterance(self._script.opening, self._request_id)

    def react(self, reply: str) -> Utterance | None:
        """The customer's next line, or None (with stop_reason set) when the conversation ends."""
        kind = classify(reply)
        if kind == ReplyKind.OTHER:
            self.stop_reason = UNRECOGNIZED_REPLY
            return None
        reactions, i = self._script.reactions.get(kind, []), self._position[kind]
        if i >= len(reactions):
            self.stop_reason = SCRIPT_DONE
            return None
        reaction = reactions[i]
        wanted = [a.to_appointment() for a in reaction.consents_to]
        if wanted and not offer_matches(reply, wanted, reaction.may_mention):
            self._mismatches += 1
            if self._mismatches >= 2:
                self.stop_reason = MISMATCH_TWICE
                return None
            return Utterance(reaction.on_mismatch, self._request_id)  # the consent line stays available
        self._position[kind] += 1
        self._request_id = reaction.request_id or self._request_id
        return Utterance(reaction.say, self._request_id, tuple(wanted),
                         tuple(a.to_appointment() for a in reaction.meanwhile))
