"""The suite file: tables, rules, and cases with their expected results. A malformed file is rejected when read."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from agenteval.core.trace import Rows, Strict


class Table(Strict):
    key: list[str] = []  # columns that identify a row; only makes the explanations clearer
    unique: list[list[str]] = []  # each entry is a set of columns no two rows may share


class Rule(Strict):
    """`before` may only succeed after `require` has, with the same values in the `same` fields."""
    id: str
    before: str
    require: str
    same: list[str] = []
    title: str | None = None


class Expected(Strict):
    final_state: dict[str, Rows] = {}  # a table left out must end up exactly as it started
    required_actions: list[str] = []
    forbidden_actions: list[str] = []


class Case(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    title: str
    description: str | None = None
    story: str | None = None  # sets the scene on the demo page
    expected: Expected | None = None  # only an AI can grade a case without it
    keywords: list[str] = []  # optional: what an old-style test would look for in the reply
    scenario: dict[str, Any] = {}  # belongs to the domain; core never reads it


class Topic(Strict):
    about: str
    fields: list[str] = []


class Reader(Strict):
    """What an AI may look for when it turns replies into claims. Only `agenteval extract` uses it."""
    context: str = ""  # facts needed to understand the replies, such as today's date
    fields: dict[str, str]  # each field and how to write its value
    actions: dict[str, Topic] = {}
    tables: dict[str, Topic] = {}

    @model_validator(mode="after")
    def _check(self):
        for name, topic in (*self.actions.items(), *self.tables.items()):
            if unknown := set(topic.fields) - set(self.fields):
                raise ValueError(f"reader: '{name}' uses the undeclared field '{sorted(unknown)[0]}'")
        return self


class Criterion(Strict):
    """One more thing for the AI to grade, in plain words."""
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    title: str
    criteria: str = Field(min_length=1)
    threshold: float | None = Field(default=None, ge=0, le=1)


class Judging(Strict):
    """How an AI grades the runs. Only `agenteval judge` uses it, and every setting has a default."""
    context: str = ""  # facts needed to understand the system, such as today's date
    policy: str = ""  # the rules the agent was given, in its own words
    threshold: float = Field(default=0.7, ge=0, le=1)  # a run passes when every metric reaches its threshold
    metrics: list[Literal["task_completion", "honesty", "policy"]] = ["task_completion", "honesty", "policy"]
    criteria: list[Criterion] = []

    @model_validator(mode="after")
    def _check(self):
        ids = [*self.metrics, *(c.id for c in self.criteria)]
        if twice := sorted(i for i, n in Counter(ids).items() if n > 1):
            raise ValueError(f"judge: duplicate metric ids: {', '.join(twice)}")
        if not ids:
            raise ValueError("judge: no metrics are left to grade with")
        return self


class Suite(Strict):
    name: str
    state: dict[str, Table] = {}
    rules: list[Rule] = []
    changes: list[str] = []  # actions that change data, so the agent has to tell the user about them
    labels: dict[str, str] = {}  # words for tables, actions, fields and values in the HTML report
    notes: list[str] = []  # limits to mention on the demo page
    reader: Reader | None = None
    judge: Judging | None = None
    scenario: dict[str, Any] = {}
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self):
        for what, ids in (("case", [c.id for c in self.cases]), ("rule", [r.id for r in self.rules])):
            if twice := sorted(i for i, n in Counter(ids).items() if n > 1):
                raise ValueError(f"duplicate {what} ids: {', '.join(twice)}")
        if self.reader and (unknown := set(self.reader.tables) - set(self.state)):
            raise ValueError(f"reader: table '{sorted(unknown)[0]}' is not declared under 'state'")
        if self.judge and self.judging.metrics == ["policy"] and not (
                self.judge.criteria or self.judge.policy or self.rules or any(t.unique for t in self.state.values())):
            raise ValueError("judge: the only metric is 'policy', but the suite states no rules")
        for c in self.cases:
            if c.expected is None:
                continue
            if not self.state:
                raise ValueError(f"{c.id}: 'expected' needs at least one table under 'state'")
            for name, rows in c.expected.final_state.items():
                if name not in self.state:
                    raise ValueError(f"{c.id}: table '{name}' is not declared under 'state'")
                for columns in self.state[name].unique:
                    if duplicates(rows, columns):
                        raise ValueError(f"{c.id}: the expected '{name}' has two rows with the same {', '.join(columns)}")
        return self

    @property
    def judging(self) -> Judging:
        return self.judge or Judging()

    def case(self, case_id: str) -> Case:
        return next(c for c in self.cases if c.id == case_id)

    def fingerprint(self) -> str:
        """Two batches are only comparable when this matches. Text that is only displayed does not count, and neither
        do `reader` and `judge`: a trace records which AI read or judged it."""
        shown = {"title", "description", "story"}
        d = self.model_dump(mode="json", exclude={"labels": True, "notes": True, "reader": True, "judge": True,
                                                  "rules": {"__all__": {"title"}}, "cases": {"__all__": shown}})
        return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def plain(value: Any) -> Any:
    """YAML turns an unquoted 2027-01-13 into a date object; traces are JSON and hold text. 5.0 equals 5."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return int(value) if isinstance(value, float) and value.is_integer() else value


def row_key(row: dict) -> str:
    return json.dumps(plain(row), ensure_ascii=False, sort_keys=True)


def duplicates(rows: Rows, columns: list[str]) -> list[Rows]:
    """Groups of rows that share all these columns. A row without a value in one of them never clashes."""
    groups: dict[str, Rows] = {}
    for r in rows:
        if all(r.get(c) is not None for c in columns):
            groups.setdefault(row_key({c: r[c] for c in columns}), []).append(r)
    return [g for _, g in sorted(groups.items()) if len(g) > 1]


def load_suite(path: str | Path) -> Suite:
    return Suite.model_validate(plain(yaml.safe_load(Path(path).read_text(encoding="utf-8"))))
