# tests/sample_project/pricing.py
class BasePricer:
    def discount(self, amount: float) -> float:
        return amount * 0.95


class StandardPricer(BasePricer):
    pass


class VipPricer(BasePricer):
    def discount(self, amount: float) -> float:
        return super().discount(amount) * 0.90


def apply_standard(amount: float) -> float:
    pricer = StandardPricer()
    return pricer.discount(amount)
