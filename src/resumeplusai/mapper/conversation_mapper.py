from sqlalchemy import select

from ..core.contracts import now
from ..schema.model import AiConversation as Conversation


def owned(uid):
    return select(Conversation).filter_by(user_id=uid, is_deleted=0)


async def acquire_conversation(db, req):
    if req.conversationId:
        return await db.scalar(
            owned(req.userId).filter_by(id=req.conversationId).with_for_update()
        )
    item = Conversation(
        user_id=req.userId,
        title="".join(req.text.split())[:6] or "新会话",
        title_source="TEMP",
        model_code=req.modelCode,
        last_used_at=now(),
        is_deleted=0,
    )
    db.add(item)
    await db.flush()
    return item


async def listing(db, q):
    return await db.scalars(
        owned(q.userId)
        .where(Conversation.id.in_(q.conversationIds))
        .order_by(Conversation.last_used_at.desc(), Conversation.id.desc())
    )


async def find(db, q, writing):
    stmt = owned(q.userId).filter_by(id=q.id)
    return await db.scalar(stmt.with_for_update() if writing else stmt)
