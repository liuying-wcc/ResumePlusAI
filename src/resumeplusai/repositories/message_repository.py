from sqlalchemy import select

from ..core.enums import MessageRole, MessageStatus
from ..database.base import now
from ..models.ai_message import AiMessage as Message


async def add(db, conversation, run, role: MessageRole, content: str, **fields):
    completed = role != MessageRole.ASSISTANT
    item = Message(
        user_id=run.user_id, conversation_id=conversation.id, chat_run_id=run.id,
        seq_no=conversation.next_seq, role=role, content=content,
        status=MessageStatus.COMPLETED if completed else MessageStatus.PENDING, started_at=now(),
        completed_at=now() if completed else None, **fields,
    )
    conversation.next_seq += 1
    db.add(item)
    await db.flush()
    return item


async def assistant(db, run_id, message_id=None):
    # 正常写入按消息 ID 定位。停止或过期回收只处理最后一条尚未结束的回答。
    stmt = select(Message).filter_by(chat_run_id=run_id, role=MessageRole.ASSISTANT)
    if message_id is not None:
        stmt = stmt.where(Message.id == message_id)
    else:
        stmt = stmt.where(Message.status.in_((MessageStatus.PENDING, MessageStatus.STREAMING)))
    return await db.scalar(stmt.order_by(Message.seq_no.desc()).limit(1).with_for_update())
