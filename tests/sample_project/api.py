# tests/sample_project/api.py
# Stubs keep sample project self-contained without runtime framework imports
class FastAPI:
    def include_router(self, router, prefix: str = "", dependencies=None):
        pass


class APIRouter:
    def __init__(self, prefix: str = "", dependencies=None):
        self.prefix = prefix

    def get(self, path: str, dependencies=None):
        def deco(fn):
            return fn
        return deco


def Depends(fn):
    return fn


from core import verify_token
from service import quote_order

app = FastAPI()
router = APIRouter(prefix="/v1")


@router.get("/price", dependencies=[Depends(verify_token)])
def get_price(subtotal: float) -> dict[str, float]:
    return {"price": quote_order(subtotal)}


app.include_router(router, prefix="/api")
