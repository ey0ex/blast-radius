# tests/sample_project/flask_app.py
class Flask:
    def __init__(self, name: str):
        self.name = name

    def route(self, rule: str, methods=None):
        def deco(fn):
            return fn
        return deco


from core import compute_price

flask_app = Flask(__name__)


@flask_app.route("/legacy-quote", methods=["POST"])
def legacy_quote(amount: float) -> float:
    return compute_price(amount)
