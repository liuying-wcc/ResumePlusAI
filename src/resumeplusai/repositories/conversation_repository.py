from sqlalchemy import select
from ..database.base import now
from ..models.ai_conversation import AiConversation as Conversation


def owned(uid, rid):
    return select(Conversation).filter_by(user_id=uid, resume_id=rid, is_deleted=0)


async def acquire_conversation(db, req):
    if req.conversationId:
        return await db.scalar(owned(req.userId, req.resumeId).filter_by(id=req.conversationId).with_for_update())
    item = Conversation(user_id=req.userId, resume_id=req.resumeId,
                        title="".join(req.text.split())[:6] or "新会话", title_source="TEMP",
                        model_code=req.modelCode, next_seq=1, last_used_at=now(), is_deleted=0)
    db.add(item)
    await db.flush()
    return item
