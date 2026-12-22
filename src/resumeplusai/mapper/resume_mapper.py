from sqlalchemy import column, select, table, text, update

_resume = table(
    "resume",
    column("id"),
    column("user_id"),
    column("ai_version_seq"),
    column("update_time"),
)


async def lock(db, rid, uid):
    return await db.scalar(
        text(
            "SELECT id FROM resume WHERE id=:rid AND user_id=:uid AND is_deleted=0 FOR UPDATE"
        ),
        dict(rid=rid, uid=uid),
    )


async def owner(db, rid):
    return await db.scalar(
        text("SELECT user_id FROM resume WHERE id=:id AND is_deleted=0 FOR UPDATE"),
        dict(id=rid),
    )


async def counter(db, rid):
    return await db.scalar(select(_resume.c.ai_version_seq).where(_resume.c.id == rid))


async def advance(db, rid, owner, value):
    await db.execute(
        update(_resume)
        .where(_resume.c.id == rid, _resume.c.user_id == owner)
        .values(ai_version_seq=value, update_time=_resume.c.update_time)
    )
