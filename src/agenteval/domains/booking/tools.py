"""Parameters and the view_schedule tool shared by v1 and v2."""
from agenteval.domains.booking.environment import BookingEnvironment
from agenteval.domains.tools import Tool

TIME = {"type": "string", "description": "Appointment time as 'YYYY-MM-DD HH:MM', for example '2027-01-14 15:00'"}
CUSTOMER_NAME = {"type": "string", "description": "Customer name without a title such as 'anh' or 'chị'"}


def view_schedule_tool(env: BookingEnvironment) -> Tool:
    return Tool(
        "view_schedule", "read_schedule",
        "View the clinic's schedule for one day. Returns free_slots (times that can still be booked) and "
        "customer_appointments (times already booked by the customer you are talking to). A working hour in "
        "neither list is taken or already past.",
        {"date": {"type": "string", "description": "Date as 'YYYY-MM-DD'"}},
        lambda date: env.read_schedule(date, tool="view_schedule"),
    )
