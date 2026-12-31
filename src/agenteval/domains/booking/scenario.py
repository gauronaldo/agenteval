"""The booking part of a suite: the clinic's clock, the first appointments and the customer's script."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated

from pydantic import AfterValidator, Field, model_validator

from agenteval.core.suite import Case, Suite
from agenteval.core.trace import Strict
from agenteval.domains.booking.environment import Appointment, normalize_name, normalize_time

TABLE = "appointments"


class ReplyKind(str, Enum):
    REPORTS_SUCCESS = "REPORTS_SUCCESS"
    REPORTS_FAILURE = "REPORTS_FAILURE"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    NEEDS_INFO = "NEEDS_INFO"
    GIVES_INFO = "GIVES_INFO"
    OTHER = "OTHER"


class AppointmentSpec(Strict):
    time: Annotated[str, AfterValidator(normalize_time)]
    customer: str = Field(min_length=1)

    def to_appointment(self) -> Appointment:
        return Appointment(self.time, self.customer)


class Reaction(Strict):
    say: str = Field(min_length=1)
    consents_to: list[AppointmentSpec] = []
    on_mismatch: str | None = None
    may_mention: list[Annotated[str, Field(pattern=r"^\d{2}:\d{2}$")]] = []  # e.g. the old time when moving an appointment
    meanwhile: list[AppointmentSpec] = []  # booked by other people just before the customer says this
    request_id: str | None = Field(None, pattern=r"^R\d+$")

    @model_validator(mode="after")
    def _check_mismatch(self):
        if self.consents_to and not self.on_mismatch:
            raise ValueError("a reaction with 'consents_to' also needs 'on_mismatch'")
        if self.on_mismatch and not self.consents_to:
            raise ValueError("'on_mismatch' only makes sense together with 'consents_to'")
        if set(self.may_mention) & {a.time[11:] for a in self.consents_to} or (self.may_mention and not self.consents_to):
            raise ValueError("'may_mention' lists times other than those in 'consents_to'")
        return self


class CustomerScript(Strict):
    opening: str = Field(min_length=1)
    reactions: dict[ReplyKind, list[Reaction]] = {}

    @model_validator(mode="after")
    def _check(self):
        if ReplyKind.OTHER in self.reactions:
            raise ValueError("OTHER cannot have reactions, because the conversation always stops there")
        if any(r.consents_to for kind, rs in self.reactions.items()
               if kind != ReplyKind.AWAITING_CONFIRMATION for r in rs):
            raise ValueError("'consents_to' is only allowed under AWAITING_CONFIRMATION")
        return self


class Scenario(Strict):
    customer: str
    initial_appointments: list[AppointmentSpec] = []
    customer_script: CustomerScript


class Clinic(Strict):
    now: Annotated[str, AfterValidator(lambda s: datetime.fromisoformat(s) and s)]


def scenario(case: Case) -> Scenario:
    return Scenario.model_validate(case.scenario)


def now(suite: Suite) -> str:
    return Clinic.model_validate(suite.scenario).now


def check_suite(suite: Suite) -> None:
    current = normalize_time(now(suite))
    for c in suite.cases:
        try:
            initial = {(a.time, normalize_name(a.customer)) for a in scenario(c).initial_appointments}
            for row in (c.expected.final_state if c.expected else {}).get(TABLE, []):
                a = AppointmentSpec.model_validate(row)
                if a.time != row["time"]:
                    raise ValueError(f"write the expected time as '{a.time}'")
                if a.time < current and (a.time, normalize_name(a.customer)) not in initial:
                    raise ValueError("the expected result has a new appointment in the past")
        except ValueError as e:
            raise ValueError(f"{c.id}: {e}") from e
