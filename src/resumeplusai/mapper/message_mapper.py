from sqlalchemy import delete, select

from ..core.contracts import MessageRole, MessageStatus, now
from ..schema.model import AiChatRun as Run
from ..schema.model import AiMessage as M
from ..schema.model import AiMessage as Message


async def add(db, conversation, run, role: MessageRole, content: str, **fields):
    completed = role != MessageRole.ASSISTANT
    item = Message(
        user_id=run.user_id,
        conversation_id=conversation.id,
        chat_run_id=run.id,
        seq_no=conversation.next_seq,
        role=role,
        content=content,
        status=MessageStatus.COMPLETED if completed else MessageStatus.PENDING,
        started_at=now(),
        completed_at=now() if completed else None,
        **fields,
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
        stmt = stmt.where(
            Message.status.in_((MessageStatus.PENDING, MessageStatus.STREAMING))
        )
    return await db.scalar(
        stmt.order_by(Message.seq_no.desc()).limit(1).with_for_update()
    )


PAGE_SIZE = 15


async def page(db, cid, before):
    stmt = (
        select(M, Run.request_id)
        .join(Run, M.chat_run_id == Run.id)
        .where(
            M.conversation_id == cid,
            M.role.in_([MessageRole.USER, MessageRole.ASSISTANT]),
        )
    )
    if before:
        stmt = stmt.where(M.seq_no < before)
    rows = (await db.execute(stmt.order_by(M.seq_no.desc()).limit(PAGE_SIZE + 1))).all()
    return rows


async def history(db, cid):
    return (
        await db.execute(
            select(
                Message.id,
                Message.role,
                Message.content,
                Message.details["contextUsage"].label("context_usage"),
                Message.input_tokens,
                Message.output_tokens,
                Message.reasoning_tokens,
            )
            .join(Run, Run.id == Message.chat_run_id)
            .where(
                Message.conversation_id == cid,
                Run.status == "SUCCEEDED",
                Message.role.in_(["user", "assistant"]),
                Message.status == "COMPLETED",
            )
            .order_by(Message.seq_no)
        )
    ).all()


async def costs(db, cid):
    return (
        await db.execute(
            select(M.role, M.actual_cost, M.estimated_cost, M.currency).where(
                M.conversation_id == cid, M.role == "assistant"
            )
        )
    ).all()


async def remove(db, cid):
    await db.execute(delete(M).where(M.conversation_id == cid))


async def refresh(db, mid):
    return await db.get(M, mid, populate_existing=True)
