# tests/sample_project/legacy.py
def compute_price(cents: int) -> int:
    return cents + 100


def run_legacy_billing() -> int:
    return compute_price(500)
