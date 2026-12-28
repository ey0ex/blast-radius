# tests/sample_project/service.py
from core import compute_price as calc_price


def quote_order(subtotal: float) -> float:
    return calc_price(subtotal)


def checkout(subtotal: float) -> dict[str, float]:
    total = quote_order(subtotal)
    return {"total": total}


def batch_checkout(items: list[float]) -> list[dict[str, float]]:
    return [checkout(x) for x in items]
