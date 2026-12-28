# tests/sample_project/dynamic.py
import core


def dynamic_invoke(amount: float) -> float:
    fn = getattr(core, "compute_price")
    return fn(amount)


def apply_any(pricer, amount: float) -> float:
    return pricer.discount(amount)
