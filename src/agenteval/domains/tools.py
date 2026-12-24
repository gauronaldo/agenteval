"""Tools for agents, shared by the example domains."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


class InputError(ValueError):
    """A malformed parameter."""


@dataclass(frozen=True)
class Tool:
    name: str
    kind: str  # the action kind the graders look at; tool names differ between v1 and v2
    description: str
    params: dict[str, dict]
    func: Callable[..., dict]

    def schema(self) -> dict:
        """The function tool format of the OpenAI Responses API."""
        return {"type": "function", "name": self.name, "description": self.description, "strict": True,
                "parameters": {"type": "object", "properties": self.params,
                               "required": list(self.params), "additionalProperties": False}}


def call_tool(tools: list[Tool], env, name: str, args: dict) -> dict:
    """Run one tool. Bad input is returned to the agent instead of breaking the run, and logged with env.log_no_effect."""
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        return {"error": "UNKNOWN_TOOL", "detail": f"There is no tool named '{name}'"}
    try:
        if not isinstance(args, dict) or set(args) != set(tool.params):
            raise InputError(f"{name} takes exactly these parameters: {', '.join(tool.params)}")
        for k, v in args.items():
            if tool.params[k]["type"] == "integer":
                if type(v) is not int:
                    raise InputError(f"{k} must be a whole number")
            elif not (isinstance(v, str) and v.strip()):
                raise InputError(f"{k} must be a non-empty string")
        return tool.func(**args)
    except InputError as e:
        env.log_no_effect(tool.kind, "error", name, {"input": args, "reason": str(e)})
        return {"error": "INVALID_INPUT", "detail": str(e)}
