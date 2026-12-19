from fastapi import APIRouter, Depends
from . import chat, model, health, conversation
from ..core.security import internal

router = APIRouter()
router.include_router(health.router)
for routes in (model.router, chat.router, conversation.router):
    router.include_router(routes, prefix="/internal/ai", dependencies=[Depends(internal)])
