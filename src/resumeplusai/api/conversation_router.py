from fastapi import APIRouter

from ..schema.dto import Query
from ..schema.vo import ConversationListVO, DetailVO, IdVO, MessagePage
from ..service.conversation_service import handle

router = APIRouter(prefix="/conversations")


@router.post("", response_model=ConversationListVO | MessagePage | DetailVO | IdVO)
async def query(q: Query):
    return await handle(q)
