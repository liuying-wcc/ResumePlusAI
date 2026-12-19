from sqlalchemy import select

from ..core.enums import MessageRole
from ..models.ai_chat_run import AiChatRun as Run
from ..models.ai_message import AiMessage as M
from ..schemas.history import MessagePage
from .message_detail_service import display_message

PAGE_SIZE = 15


async def page(db, cid, before):
    stmt = select(M, Run.request_id).join(Run, M.chat_run_id == Run.id).where(
        M.conversation_id == cid, M.role.in_([MessageRole.USER, MessageRole.ASSISTANT]),
    )
    if before:
        stmt = stmt.where(M.seq_no < before)
    rows = (await db.execute(stmt.order_by(M.seq_no.desc()).limit(PAGE_SIZE + 1))).all()
    return MessagePage(
        before=str(rows[PAGE_SIZE - 1][0].seq_no) if len(rows) > PAGE_SIZE else None,
        items=[display_message(m, rid) for m, rid in reversed(rows[:PAGE_SIZE])],
    )
