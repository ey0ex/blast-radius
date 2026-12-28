# tests/sample_project/core.py
def compute_price(amount: float, tax: float = 0.1) -> float:
    return round(amount * (1.0 + tax), 2)


def verify_token(token: str = "ok") -> bool:
    return bool(token)


def unused_helper(x: int) -> int:
    return x * 42
