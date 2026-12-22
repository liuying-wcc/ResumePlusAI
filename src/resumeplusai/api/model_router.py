from fastapi import APIRouter

from ..schema.vo import ModelsVO
from ..service.model_service import list_models

router = APIRouter(prefix="/models")


@router.get("", response_model=ModelsVO)
async def models():
    return list_models()
