from fastapi import APIRouter, HTTPException

from ..core.contracts import RequestError
from ..schema.dto import Query
from ..schema.vo import ConversationListVO, DetailVO, IdVO, MessagePage
from ..service.conversation_service import handle

router = APIRouter(prefix="/conversations")


@router.post("", response_model=ConversationListVO | MessagePage | DetailVO | IdVO)
async def query(q: Query):
    try:
        return await handle(q)
    except RequestError as exc:
        raise HTTPException(exc.status, exc.detail) from exc
