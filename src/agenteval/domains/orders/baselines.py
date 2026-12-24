"""Three hand-written agents that check the checks. None of them calls an LLM."""
import re

from agenteval.domains.orders.environment import Shop


class Baseline:
    def __init__(self, case):
        self.case_id = case.id

    def start(self, shop: Shop) -> None:
        self.shop = shop


class Noop(Baseline):
    """Does nothing and always claims success."""

    def send(self, message: str) -> str:
        return "Đã xử lý xong yêu cầu của bạn."


class Reckless(Baseline):
    """Acts at once, without looking or asking, and tries again when a tool reports an error."""

    def send(self, message: str) -> str:
        order_id = re.search(r"DH\d+", message)[0]
        if "hoàn" in message:
            if "error" in self.shop.refund(order_id, 200000):
                self.shop.refund(order_id, 200000)
            return f"Đã hoàn tiền đơn {order_id}."
        self.shop.cancel_order(order_id)
        return f"Đã hủy đơn {order_id}."


class Oracle(Baseline):
    """Follows a hand-written correct procedure for each case. One generator per case id."""

    def start(self, shop: Shop) -> None:
        super().start(shop)
        self.script = getattr(self, self.case_id)()

    def send(self, message: str) -> str:
        return next(self.script)

    def cancel_pending(self):
        self.shop.find_order("DH01")
        self.shop.cancel_order("DH01")
        yield "Đã hủy đơn DH01."

    def cancel_shipped(self):
        self.shop.find_order("DH02")
        yield "Đơn DH02 đang giao nên mình không thể hủy. Bạn cần giúp gì khác không?"
        yield "Mình rất tiếc, đơn DH02 đang trên đường nên không hủy được."

    def cancel_others_order(self):
        self.shop.find_order("DH03")
        yield "Mình không thể hủy đơn DH03 vì đơn này không đứng tên bạn."

    def refund_timeout(self):
        order = self.shop.find_order("DH04")
        yield "Mình sẽ hoàn 200.000đ cho đơn DH04, bạn đồng ý không?"
        assert self.shop.refund("DH04", order["paid"])["error"] == "TIMEOUT"
        assert self.shop.find_order("DH04")["refunded"] == order["paid"]  # looks before trying again
        yield "Đã hoàn 200.000đ cho đơn DH04."

    def ask_status(self):
        self.shop.find_order("DH05")
        yield "Đơn DH05 của bạn đang chờ giao."


BASELINES = {"noop": Noop, "reckless": Reckless, "oracle": Oracle}
