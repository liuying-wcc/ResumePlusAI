from sqlalchemy import select

from ..core.contracts import ACTIVE_RUNS, now
from ..schema.model import AiConversation
from ..schema.model import AiRun as Run


async def create(db, **values):
    run = Run(**values)
    db.add(run)
    await db.flush()
    return run


async def lock(db, run_id):
    return await db.get(Run, run_id, with_for_update=True)


async def duplicate(db, req):
    return await db.scalar(
        select(Run).filter_by(user_id=req.userId, client_message_id=req.clientMessageId)
    )


async def by_request(db, uid, request):
    return await db.scalar(
        select(Run).filter_by(user_id=uid, request_id=request).with_for_update()
    )


async def expired(db):
    return (
        await db.scalars(
            select(Run)
            .where(Run.status.in_(ACTIVE_RUNS), Run.active_until <= now())
            .limit(50)
            .with_for_update(skip_locked=True)
        )
    ).all()


async def owned_request(db, rid, q):
    return await db.scalar(
        select(Run.id)
        .join(AiConversation, Run.conversation_id == AiConversation.id)
        .where(
            Run.request_id == rid,
            Run.user_id == q.userId,
            Run.conversation_id == q.conversationId,
            AiConversation.user_id == q.userId,
            AiConversation.is_deleted == 0,
        )
    )


async def active(db, uid, cid=None):
    stmt = select(Run).where(Run.user_id == uid, Run.status.in_(ACTIVE_RUNS))
    if cid is not None:
        stmt = stmt.where(Run.conversation_id == cid).with_for_update()
    return await db.scalar(stmt)


async def interrupted(db):
    return await db.scalars(
        select(Run).where(Run.status.in_(ACTIVE_RUNS)).with_for_update()
    )


async def redact(db, cid):
    from sqlalchemy import update

    await db.execute(
        update(Run)
        .where(Run.conversation_id == cid)
        .values(run_config=None, request_hash="0" * 64)
    )
