from sqlalchemy import text

from ..core.contracts import now


async def upsert(db, row):
    columns = ",".join(row)
    binds = ",".join(":" + k for k in row)
    changes = ",".join(
        f"{k}=:{k}" for k in row if k not in ("call_id", "tool_call_id", "started_at")
    )
    await db.execute(
        text(
            f"INSERT INTO ai_model_call ({columns}) VALUES ({binds}) ON DUPLICATE KEY UPDATE {changes}"
        ),
        row,
    )


async def close_pending(db, run_id, state):
    await db.execute(
        text(
            "UPDATE ai_model_call SET status=:state,finished_at=:ts WHERE chat_run_id=:rid AND status='RUNNING'"
        ),
        dict(state=state, ts=now(), rid=run_id),
    )


async def remove(db, cid):
    await db.execute(
        text(
            "DELETE FROM ai_model_call WHERE chat_run_id IN (SELECT id FROM ai_chat_run WHERE conversation_id=:cid)"
        ),
        dict(cid=cid),
    )
