from fastapi import APIRouter
from ..pricing.catalog import load_catalog
from ..llm.factory import configured
from ..core.config import settings

router = APIRouter()


@router.get("/models")
async def models():
    adapters = configured(settings)
    preferred = load_catalog().default_model
    default = preferred if preferred in adapters else next(iter(adapters), None)
    return {"models": [{"modelCode": code, "modelName": adapter.config.name, "contextLimit": adapter.config.limit,
                        "initialTokens": 0, "defaultModel": code == default} for code, adapter in adapters.items()]}
