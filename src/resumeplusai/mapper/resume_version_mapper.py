from sqlalchemy import delete, func, select

from ..schema.model import ResumeVersion as V


def pending(q):
    return (
        V.resume_id == q.resumeId,
        V.user_id == q.userId,
        V.is_adopted.is_(False),
        V.conversation_id.is_not(None),
        V.request_id != f"original:{q.resumeId}",
    )


async def counts(db, q):
    return dict(
        (
            await db.execute(
                select(V.conversation_id, func.count(V.id))
                .where(*pending(q))
                .group_by(V.conversation_id)
            )
        ).all()
    )


async def remove(db, q):
    await db.execute(delete(V).where(*pending(q), V.conversation_id == q.id))


async def maximum(db, rid):
    return await db.scalar(select(func.max(V.version_no)).where(V.resume_id == rid))


async def insert(db, **values):
    row = V(**values)
    db.add(row)
    await db.flush()
    return row


async def by_request(db, uid, rid):
    return await db.scalar(select(V.id).where(V.user_id == uid, V.request_id == rid))
