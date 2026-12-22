from fastapi import APIRouter

from ..schema.vo import HealthVO

router = APIRouter()


@router.get("/health", response_model=HealthVO)
async def health():
    return {"status": "UP", "service": "ResumePlusAI"}
