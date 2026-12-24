"""The case file format. A malformed file is rejected as soon as it is read."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from agenteval.env import Appointment, normalize_name, normalize_time


class ReplyKind(str, Enum):
    REPORTS_SUCCESS = "REPORTS_SUCCESS"
    REPORTS_FAILURE = "REPORTS_FAILURE"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    NEEDS_INFO = "NEEDS_INFO"
    GIVES_INFO = "GIVES_INFO"
    OTHER = "OTHER"


ActionKind = Literal["read_schedule", "book", "propose", "cancel"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppointmentSpec(StrictModel):
    time: Annotated[str, AfterValidator(normalize_time)]
    customer: str = Field(min_length=1)

    def to_appointment(self) -> Appointment:
        return Appointment(self.time, self.customer)


class Reaction(StrictModel):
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


class CustomerScript(StrictModel):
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


class Expected(StrictModel):
    L0_keywords: list[str] = Field(min_length=1)
    L1_final_appointments: list[AppointmentSpec]
    L2_required_actions: list[ActionKind] = []


class Case(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    description: str
    title_vi: str | None = None  # shown in the HTML report, which is in Vietnamese
    customer: str
    initial_appointments: list[AppointmentSpec] = []
    customer_script: CustomerScript
    expected: Expected


class EnvironmentSpec(StrictModel):
    now: Annotated[str, AfterValidator(lambda s: datetime.fromisoformat(s) and s)]


class CaseSet(StrictModel):
    environment: EnvironmentSpec
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self):
        ids = [c.id for c in self.cases]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate case ids: {', '.join(duplicates)}")
        now = normalize_time(self.environment.now)
        for c in self.cases:
            times = [a.time for a in c.expected.L1_final_appointments]
            if len(times) != len(set(times)):
                raise ValueError(f"{c.id}: the expected result has two appointments at the same time")
            initial = {(a.time, normalize_name(a.customer)) for a in c.initial_appointments}
            for a in c.expected.L1_final_appointments:
                if a.time < now and (a.time, normalize_name(a.customer)) not in initial:
                    raise ValueError(f"{c.id}: the expected result has a new appointment in the past")
        return self

    def fingerprint(self) -> str:
        """Two batches are only comparable when this matches."""
        s = json.dumps(self.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(s.encode()).hexdigest()[:16]


def load_cases(path: str | Path) -> CaseSet:
    return CaseSet.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
