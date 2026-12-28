# tests/sample_project/recursion.py
def factorial(n: int) -> int:
    if n <= 1:
        return 1
    return n * factorial(n - 1)


def run_factorial(n: int) -> int:
    return factorial(n)


def is_even(n: int) -> bool:
    if n == 0:
        return True
    return is_odd(n - 1)


def is_odd(n: int) -> bool:
    if n == 0:
        return False
    return is_even(n - 1)


def parity_check(n: int) -> bool:
    return is_odd(n)
