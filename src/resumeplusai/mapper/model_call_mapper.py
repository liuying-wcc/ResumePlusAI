from sqlalchemy import select, update
from sqlalchemy.dialects.mysql import insert

from ..core.contracts import now
from ..schema.model import AiModelCall as Call
from ..schema.model import AiRun


async def upsert(db, row):
    stmt = insert(Call).values(**row)
    await db.execute(
        stmt.on_duplicate_key_update(
            **{k: stmt.inserted[k] for k in row if k not in {"call_id", "started_at"}}
        )
    )


async def close_pending(db, run_id, state):
    await db.execute(
        update(Call)
        .where(Call.run_id == run_id, Call.status == "RUNNING")
        .values(status=state, finished_at=now())
    )


async def remove(db, cid):
    await db.execute(
        update(Call)
        .where(Call.run_id.in_(select(AiRun.id).filter_by(conversation_id=cid)))
        .values(detail=None, provider_request_id=None)
    )
