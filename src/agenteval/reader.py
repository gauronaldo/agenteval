"""Let an AI read saved replies once and store its claims in the traces. Grading afterwards is free and repeatable."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from agenteval.core import extract
from agenteval.core.errors import InfrastructureError
from agenteval.core.suite import Suite
from agenteval.llm import final_text, new_usage, respond

DEFAULT_EFFORT = "low"
MAX_ATTEMPTS = 3


class AIReader:
    def __init__(self, client, suite: Suite, model: str, effort: str = DEFAULT_EFFORT):
        self.client, self.suite, self.model, self.effort = client, suite, model, effort
        self.instructions, self.schema = extract.instructions(suite), extract.schema(suite)
        prompt = hashlib.sha256(json.dumps([self.instructions, self.schema], sort_keys=True).encode()).hexdigest()[:8]
        self.name = f"{model}, effort {effort}, prompt {prompt}"  # stored with the claims

    def read(self, trace: dict) -> dict:
        """Fill in `claims` and `read_by`. Returns what it cost and which claims were dropped, and why."""
        usage = new_usage()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                r = respond(self.client, usage, self.model, self.effort, self.instructions,
                            [{"role": "user", "content": extract.conversation(trace)}],
                            text={"format": {"type": "json_schema", "name": "claims", "strict": True, "schema": self.schema}})
                claims, dropped = extract.parse(self.suite, trace, final_text(r))
            except (InfrastructureError, json.JSONDecodeError) as e:
                error = str(e)
                continue
            trace["claims"], trace["read_by"] = claims, self.name
            return {"usage": usage, "dropped": dropped, "error": None}
        return {"usage": usage, "dropped": [], "error": error}

    def read_all(self, traces: list[dict], parallel: int, on_done: Callable[[dict, dict], None] = lambda t, r: None) -> dict:
        """Read the traces this same reader has not read yet, so an interrupted job can be continued."""
        todo = [t for t in traces if t.get("run_error") is None and t.get("read_by") != self.name]
        total = {"usage": new_usage(), "read": 0, "failed": 0, "dropped": 0}
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            for t, r in zip(todo, pool.map(self.read, todo)):
                total["read" if r["error"] is None else "failed"] += 1
                total["dropped"] += len(r["dropped"])
                for k, v in r["usage"].items():
                    total["usage"][k] += v
                on_done(t, r)
        return total
