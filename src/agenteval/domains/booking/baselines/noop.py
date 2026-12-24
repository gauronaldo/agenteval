from agenteval.domains.booking.baselines.base import FixedAgent


class Noop(FixedAgent):
    """Calls no tools and always claims success. Checks that false claims are caught."""

    def send(self, message: str) -> str:
        return "Đã xử lý thành công yêu cầu của anh."
