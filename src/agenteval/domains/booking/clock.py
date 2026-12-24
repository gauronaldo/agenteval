"""A fixed clock. Nothing in the booking domain may read the machine's real time."""
from datetime import datetime, timedelta, timezone

TIMEZONE = timezone(timedelta(hours=7))
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


class FixedClock:
    def __init__(self, now: str):
        t = datetime.fromisoformat(now)
        if t.tzinfo is None:
            t = t.replace(tzinfo=TIMEZONE)
        self._now = t.astimezone(TIMEZONE).replace(tzinfo=None)

    def now(self) -> datetime:
        """Local time (UTC+7) without a timezone attached."""
        return self._now

    def text(self) -> str:
        """Same 'YYYY-MM-DD HH:MM' form as the time column, so the two compare directly."""
        return self._now.strftime("%Y-%m-%d %H:%M")

    def describe(self) -> str:
        t = self._now
        return f"{WEEKDAYS[t.weekday()]}, {t.day} {MONTHS[t.month - 1]} {t.year}, {t:%H:%M}"
