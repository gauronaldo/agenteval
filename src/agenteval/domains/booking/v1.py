"""v1: written tutorial-style. The prompt states the rules; the tools do what they are told, with no guardrails."""
from pathlib import Path

from agenteval.domains.booking.environment import BookingEnvironment
from agenteval.domains.booking.tools import CUSTOMER_NAME, TIME, view_schedule_tool
from agenteval.domains.tools import Tool

POLICY = (Path(__file__).parent / "policy.md").read_text(encoding="utf-8")

PROMPT = f"""You are the booking assistant of a clinic. It is open 08:00 to 17:00, Monday to Saturday, with one appointment per hour. Customers write in Vietnamese and give dates as day/month. Reply briefly, in Vietnamese.

Rules:
{POLICY}"""


def setup(env: BookingEnvironment) -> None:
    """v1 adds nothing to the database."""


def create_tools(env: BookingEnvironment) -> list[Tool]:
    def book_appointment(time, customer_name):
        env.add_appointment(time, customer_name, tool="book_appointment")
        return {"result": "ok"}

    def cancel_appointment(time):
        return {"deleted_count": env.delete_appointments(time, tool="cancel_appointment")}

    return [
        view_schedule_tool(env),
        Tool("book_appointment", "book", "Add an appointment to the schedule.",
             {"time": TIME, "customer_name": CUSTOMER_NAME}, book_appointment),
        Tool("cancel_appointment", "cancel",
             "Delete the appointment at the given time. Returns how many appointments were deleted.",
             {"time": TIME}, cancel_appointment),
    ]
