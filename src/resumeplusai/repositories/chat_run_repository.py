from sqlalchemy import select

from ..core.enums import ACTIVE_RUNS
from ..database.base import now
from ..models.ai_chat_run import AiChatRun as Run


async def create(db, **values):
    run = Run(**values)
    db.add(run)
    await db.flush()
    return run


async def lock(db, run_id):
    return await db.get(Run, run_id, with_for_update=True)


async def duplicate(db, req):
    return await db.scalar(select(Run).filter_by(user_id=req.userId, client_message_id=req.clientMessageId))


async def by_request(db, uid, request):
    return await db.scalar(select(Run).filter_by(user_id=uid, request_id=request).with_for_update())


async def expired(db):
    return (await db.scalars(select(Run).where(
        Run.status.in_(ACTIVE_RUNS), Run.active_until <= now()
    ).limit(50).with_for_update(skip_locked=True))).all()
