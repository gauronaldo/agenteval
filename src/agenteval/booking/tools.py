"""The Tool type, and the view_schedule tool shared by v1 and v2."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from agenteval.env import BookingEnvironment, InputError

TIME = {"type": "string", "description": "Appointment time as 'YYYY-MM-DD HH:MM', for example '2027-01-14 15:00'"}
CUSTOMER_NAME = {"type": "string", "description": "Customer name without a title such as 'anh' or 'chị'"}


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


def call_tool(tools: list[Tool], env: BookingEnvironment, name: str, args: dict) -> dict:
    """Run one tool. Bad input is returned to the agent instead of breaking the run."""
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        return {"error": "UNKNOWN_TOOL", "detail": f"There is no tool named '{name}'"}
    try:
        if not isinstance(args, dict) or set(args) != set(tool.params):
            raise InputError(f"{name} takes exactly these parameters: {', '.join(tool.params)}")
        if not all(isinstance(v, str) and v.strip() for v in args.values()):
            raise InputError("Every parameter must be a non-empty string")
        return tool.func(**args)
    except InputError as e:
        env.log_no_effect(tool.kind, "error", name, {"input": args, "reason": str(e)})
        return {"error": "INVALID_INPUT", "detail": str(e)}


def view_schedule_tool(env: BookingEnvironment) -> Tool:
    return Tool(
        "view_schedule", "read_schedule",
        "View the clinic's schedule for one day. Returns free_slots (times that can still be booked) and "
        "customer_appointments (times already booked by the customer you are talking to). A working hour in "
        "neither list is taken or already past.",
        {"date": {"type": "string", "description": "Date as 'YYYY-MM-DD'"}},
        lambda date: env.read_schedule(date, tool="view_schedule"),
    )
