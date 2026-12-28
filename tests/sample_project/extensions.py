# tests/sample_project/extensions.py
from pricing import VipPricer


class EnterprisePricer(VipPricer):
    def discount(self, amount: float) -> float:
        return amount * 0.75
