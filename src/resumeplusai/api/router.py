from secrets import compare_digest

from fastapi import APIRouter, Depends, Header, HTTPException

from ..core.settings import settings
from . import chat_router as chat
from . import conversation_router as conversation
from . import health_router as health
from . import model_router as model
from . import recommend_router as recommend


def internal(x_ai_service_token: str = Header(default="")):
    secret = settings.internal_service_token.get_secret_value()
    if not secret or not compare_digest(secret.encode(), x_ai_service_token.encode()):
        raise HTTPException(403, "内部访问受限")


router = APIRouter()
router.include_router(health.router)
for routes in (model.router, chat.router, conversation.router, recommend.router):
    router.include_router(
        routes, prefix="/internal/ai", dependencies=[Depends(internal)]
    )
