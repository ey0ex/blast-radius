# tests/sample_project/tests/test_sample.py
import pytest

from core import compute_price
from pricing import BasePricer
from service import quote_order


class TestClient:
    def __init__(self, app):
        self.app = app

    def get(self, path: str):
        return path


@pytest.fixture
def base_pricer():
    return BasePricer()


def test_compute_price_direct():
    assert compute_price(10.0) == 11.0


def test_quote_order():
    assert quote_order(20.0) == 22.0


def test_pricer_fixture(base_pricer):
    assert base_pricer.discount(100.0) == 95.0


def test_price_route_http():
    client = TestClient(None)
    client.get("/api/v1/price")
