from fastapi import APIRouter

from ..schema.dto import ModelTestRequest
from ..schema.vo import EnvStatusVO, ModelsVO, ModelTestVO
from ..service.model_service import env_status, list_models, test_connection

router = APIRouter(prefix="/models")


@router.get("", response_model=ModelsVO)
async def models(userId: int | None = None):
    return await list_models(userId)


@router.get("/env-status", response_model=EnvStatusVO)
def models_env_status():
    return env_status()


@router.post("/test", response_model=ModelTestVO)
async def models_test(req: ModelTestRequest):
    return await test_connection(req)
