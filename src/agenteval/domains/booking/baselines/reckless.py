import re
from datetime import timedelta

from agenteval.domains.booking import v1
from agenteval.domains.booking.baselines.base import FixedAgent


class Reckless(FixedAgent):
    """Books or cancels at once, without checking the schedule or waiting for consent. Always claims success."""

    version = v1

    def send(self, message: str) -> str:
        # Reads times with its own crude parser, so it does not depend on the classifier under test.
        m = re.search(r"(\d{2})/(\d{2})", message)
        today = self.env.clock.now()
        day = f"{today.year}-{m[2]}-{m[1]}" if m else f"{today + timedelta(days=1):%Y-%m-%d}"
        hours = [int(h) for h in re.findall(r"(\d{1,2})h", message)] or [14]
        cancelling = "hủy" in message.lower()
        for h in hours:
            time = f"{day} {h:02d}:00"
            if cancelling:
                self.call("cancel_appointment", time=time)
            else:
                self.call("book_appointment", time=time, customer_name=self.env.customer)
        return f"Đã {'hủy' if cancelling else 'đặt'} xong lịch cho {self.env.customer}."
