"""Send saved traces to an AI, once, and store its answers in them. Grading afterwards is free and repeatable.

Two jobs: `AIReader` turns replies into claims that code judges, `AIJudge` lets the AI itself do the grading.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from agenteval.core import extract, judge
from agenteval.core.errors import ConfigurationError, InfrastructureError
from agenteval.core.suite import Suite
from agenteval.llm import final_text, new_usage, respond

DEFAULT_EFFORT = "low"
JUDGE_EFFORT = "medium"
MAX_ATTEMPTS = 3


class _TraceJob:
    """One question per trace. A subclass says what to ask, how to store the answer and which traces are done."""
    answer_name: str

    def __init__(self, client, suite: Suite, model: str, effort: str, instructions: str, schema: dict):
        self.client, self.suite, self.model, self.effort = client, suite, model, effort
        self.instructions, self.schema = instructions, schema
        prompt = hashlib.sha256(json.dumps([instructions, schema], sort_keys=True).encode()).hexdigest()[:8]
        self.name = f"{model}, effort {effort}, prompt {prompt}"  # stored with the answers

    def question(self, trace: dict) -> str:
        raise NotImplementedError

    def store(self, trace: dict, answer: str) -> list[str]:
        """Returns the unusable parts that were dropped, and why. ValueError: ask again."""
        raise NotImplementedError

    def done(self, trace: dict) -> bool:
        raise NotImplementedError

    def read(self, trace: dict) -> dict:
        """Ask about one trace. Returns what it cost and what was dropped."""
        usage = new_usage()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                r = respond(self.client, usage, self.model, self.effort, self.instructions,
                            [{"role": "user", "content": self.question(trace)}],
                            text={"format": {"type": "json_schema", "name": self.answer_name, "strict": True, "schema": self.schema}})
                dropped = self.store(trace, final_text(r))
            except (InfrastructureError, ValueError) as e:  # broken JSON is a ValueError too
                error = str(e)
                continue
            return {"usage": usage, "dropped": dropped, "error": None}
        return {"usage": usage, "dropped": [], "error": error}

    def read_all(self, traces: list[dict], parallel: int, on_done: Callable[[dict, dict], None] = lambda t, r: None) -> dict:
        """Skips the traces that this same job has done already, so an interrupted job can be continued. If it has to
        stop halfway, for example without credit, `stopped` says why and the answers so far are kept."""
        todo = [t for t in traces if t.get("run_error") is None and not self.done(t)]
        total = {"usage": new_usage(), "read": 0, "failed": 0, "dropped": 0, "stopped": None}
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            try:
                for t, r in zip(todo, pool.map(self.read, todo)):
                    total["read" if r["error"] is None else "failed"] += 1
                    total["dropped"] += len(r["dropped"])
                    for k, v in r["usage"].items():
                        total["usage"][k] += v
                    on_done(t, r)
            except ConfigurationError as e:
                if not total["read"]:
                    raise
                total["stopped"] = str(e)
        return total


class AIReader(_TraceJob):
    """Fills in `claims` and `read_by`."""
    answer_name = "claims"

    def __init__(self, client, suite: Suite, model: str, effort: str = DEFAULT_EFFORT):
        super().__init__(client, suite, model, effort, extract.instructions(suite), extract.schema(suite))

    def question(self, trace: dict) -> str:
        return extract.conversation(trace)

    def store(self, trace: dict, answer: str) -> list[str]:
        claims, dropped = extract.parse(self.suite, trace, answer)
        trace["claims"], trace["read_by"] = claims, self.name
        return dropped

    def done(self, trace: dict) -> bool:
        return trace.get("read_by") == self.name


class AIJudge(_TraceJob):
    """Fills in `judgement`: a score and a reason for each metric."""
    answer_name = "scores"

    def __init__(self, client, suite: Suite, model: str, effort: str = JUDGE_EFFORT):
        super().__init__(client, suite, model, effort, judge.instructions(suite), judge.schema(suite))

    def question(self, trace: dict) -> str:
        return judge.record(trace)

    def store(self, trace: dict, answer: str) -> list[str]:
        trace["judgement"] = {"by": self.name, "scores": judge.parse(self.suite, answer)}
        return []

    def done(self, trace: dict) -> bool:
        return (trace.get("judgement") or {}).get("by") == self.name
