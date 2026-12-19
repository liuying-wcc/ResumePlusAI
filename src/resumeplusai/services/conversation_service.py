from ..repositories.conversation_repository import acquire_conversation
from ..core.exceptions import ChatError
from ..database.base import now


async def acquire(db, req):
    conversation = await acquire_conversation(db, req)
    if not conversation or req.conversationId and conversation.id != req.conversationId:
        raise ChatError("NOT_FOUND", "会话不可用")
    conversation.last_used_at = now()
    conversation.model_code = req.modelCode
    return conversation
