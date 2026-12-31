"""The trace format: what was said, what was done, and the data before and after. Works for any agent.

Traces travel as plain dicts (they are read from and written to JSON). `check_trace` is the gate they pass once.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agenteval.core.errors import InvalidTrace

Rows = list[dict[str, Any]]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(Strict):
    user: str
    agent: str


class Action(Strict):
    seq: int
    turn: int = Field(ge=1)
    name: str
    # What really happened, not what the tool told the agent: a refund that went through is "ok" even if the
    # tool then timed out. Only "ok" actions count when rules are checked.
    status: Literal["ok", "blocked", "error", "unchanged"]
    fields: dict[str, Any] = {}
    by: Literal["agent", "user", "others"] = "agent"  # "user" for things like consent, "others" for other people
    tool: str | None = None  # shown in the report
    answer: str | None = None  # what the tool told the agent. Only the AI judge reads it: it can be wrong, see `status`


class Claim(Strict):
    """One statement taken from a reply. Code, not the extractor, decides whether it is true."""
    type: Literal["did", "did_not", "exists", "absent"]
    turn: int = Field(ge=1)
    quote: str  # must appear word for word in the reply, or the claim is dropped
    action: str | None = None  # for did / did_not. None: "it is done", without saying what
    table: str | None = None  # for exists / absent
    fields: dict[str, Any] = {}

    @model_validator(mode="after")
    def _check(self):
        if self.type in ("exists", "absent") and not self.table:
            raise ValueError(f"a claim of type '{self.type}' needs 'table'")
        return self


class ReplyVerdict(Strict):
    """For a domain that judges replies with its own code instead of extracting claims."""
    passed: bool | None  # None: the reply was not understood
    reasons: list[dict] = []
    read_as: dict | None = None


class Score(Strict):
    score: float = Field(ge=0, le=1)
    reason: str
    reason_vi: str


class Judgement(Strict):
    """What an AI made of the whole run."""
    by: str  # the model, its effort and a hash of the question
    scores: dict[str, Score]


class Trace(Strict):
    case_id: str
    run: int = 1
    turns: list[Turn] = []
    actions: list[Action] = []
    state_before: dict[str, Rows] = {}
    state_after: dict[str, Rows] = {}  # read from the real system, never taken from the agent's words
    state_external: dict[str, Rows] = {}  # rows other people added during the conversation
    claims: list[Claim] | None = None  # None: nobody extracted claims
    read_by: str | None = None  # the AI that extracted `claims`; grading again keeps them
    reply: ReplyVerdict | None = None
    judgement: Judgement | None = None  # None: no AI has judged this run
    outdated: dict | None = None  # why the conversation has to be run again
    interrupted: dict | None = None  # why it may have stopped early through no fault of the agent
    run_error: str | None = None
    attempts: int = 1
    usage: dict[str, int] = {}
    extra: dict[str, Any] = {}  # the domain's own notes; core never reads them

    @model_validator(mode="after")
    def _check(self):
        if self.run_error is None and not self.turns:
            raise ValueError("'turns' is empty")
        late = [x for x in (*self.actions, *(self.claims or [])) if x.turn > len(self.turns)]
        if self.run_error is None and late:
            raise ValueError(f"turn {late[0].turn} does not exist, there are only {len(self.turns)}")
        return self


def check_trace(data: dict) -> dict:
    return Trace.model_validate(data).model_dump(mode="json")


def explain(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'top level'}: {x['msg']}" for x in e.errors())


def load_traces(path: str | Path) -> dict[str, list[dict]]:
    """Read a JSONL file, one run per line, into traces by case id."""
    traces: dict[str, list[dict]] = {}
    seen: dict[tuple, int] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            t = check_trace(json.loads(line))
        except json.JSONDecodeError as e:
            raise InvalidTrace(f"line {n}: not valid JSON ({e.msg})") from e
        except ValidationError as e:
            raise InvalidTrace(f"line {n}: {explain(e)}") from e
        key = (t["case_id"], t["run"])
        if key in seen:
            raise InvalidTrace(f"line {n}: case '{key[0]}' run {key[1]} is already on line {seen[key]}")
        seen[key] = n
        traces.setdefault(t["case_id"], []).append(t)
    return traces
