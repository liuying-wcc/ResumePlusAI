import json

from sqlalchemy import select, update

from ..core.contracts import ChatError, now
from ..schema.model import AiMessage, AiRun
from ..schema.model import AiToolCall as Call


async def upsert(db, row):
    rec = await db.scalar(
        select(Call).filter_by(
            run_id=row["run_id"],
            model_call_id=row["model_call_id"],
            provider_tool_call_id=row["provider_tool_call_id"],
        )
    )
    if not rec:
        raise ChatError("CALL_CONFLICT", "工具回执缺少配对请求")
    for key in (
        "tool_call_id",
        "tool_index",
        "status",
        "started_at",
        "finished_at",
        "duration_ms",
        "error_code",
        "result_summary",
    ):
        setattr(rec, key, row[key])
    msg = await db.get(AiMessage, rec.result_message_id)
    msg.content = row.get("content") or json.dumps(
        {
            "success": False,
            "error": {"code": row["error_code"] or "INTERRUPTED", "outcome": "UNKNOWN"},
        }
    )
    msg.status = rec.status
    msg.started_at = rec.started_at or msg.started_at
    msg.completed_at = rec.finished_at


async def close_pending(db, run_id, state):
    stmt = select(Call).where(Call.run_id == run_id, Call.status == "RUNNING")
    for rec in await db.scalars(stmt):
        rec.status = state
        rec.finished_at = now()
        msg = await db.get(AiMessage, rec.result_message_id)
        msg.status = state
        msg.completed_at = rec.finished_at


async def remove(db, cid):
    await db.execute(
        update(Call)
        .where(Call.run_id.in_(select(AiRun.id).filter_by(conversation_id=cid)))
        .values(arguments=None, result_summary=None)
    )
