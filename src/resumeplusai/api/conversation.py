from fastapi import APIRouter, HTTPException
from sqlalchemy import select, delete, func, text as sql
from ..core.config import settings
from ..core.enums import ACTIVE_RUNS
from ..database.session import Session
from ..database.base import now
from ..llm.factory import configured
from ..models.ai_conversation import AiConversation as C
from ..models.ai_chat_run import AiChatRun as R
from ..models.ai_message import AiMessage as M
from ..models.resume_version import ResumeVersion as V
from ..streaming.cancellation import cancel_local
from ..pricing.calculator import summarize_costs
from ..repositories.conversation_repository import owned
from ..schemas.conversation import Query
from ..services import context_service, history_service, chat_run_service

router = APIRouter()


@router.post("/conversations")
async def query(q: Query):
    scope = owned(q.userId, q.resumeId)
    active = select(R).where(R.user_id == q.userId, R.status.in_(ACTIVE_RUNS))
    pending = (V.resume_id == q.resumeId, V.user_id == q.userId, V.is_adopted.is_(False),
               V.conversation_id.is_not(None), V.request_id != f"original:{q.resumeId}")
    stopped = None
    async with Session.begin() as db:
        if q.action == "list":
            rows = await db.scalars(scope.order_by(C.last_used_at.desc(), C.id.desc()))
            counts = dict((await db.execute(select(V.conversation_id, func.count(V.id))
                          .where(*pending).group_by(V.conversation_id))).all())
            run = await db.scalar(active)
            return dict(busy=bool(run), items=[
                dict(id=str(c.id), title=c.title, modelCode=c.model_code,
                     pendingVersions=counts.get(c.id, 0), running=bool(run and c.id == run.conversation_id),
                     requestId=run.request_id if run and c.id == run.conversation_id else None,
                     lastUsedAt=c.last_used_at.isoformat()+"Z") for c in rows])
        if q.action == "delete":
            # Use the same resume -> conversation -> run order as creation and publication.
            owner = await db.scalar(sql("SELECT id FROM resume WHERE id=:rid AND user_id=:uid AND is_deleted=0 FOR UPDATE"),
                                    {"rid": q.resumeId, "uid": q.userId})
            if not owner:
                raise HTTPException(404)
        stmt = scope.filter_by(id=q.id)
        writing = q.action in ("rename","touch","delete")
        c = await db.scalar(stmt.with_for_update() if writing else stmt)
        if not c:
            raise HTTPException(404)
        if q.action == "messages":
            return await history_service.page(db, c.id, q.before)
        if q.action == "detail":
            models = configured(settings)
            code = q.modelCode or c.model_code
            if not q.modelCode and code in ("QWEN", "DEEPSEEK"):
                code = next((k for k, v in models.items() if v.config.provider == code), None)
            adapter = models.get(code)
            if q.modelCode and not adapter:
                raise HTTPException(422, "模型未启用")
            rows = await context_service.history(db, c.id)
            costs = (await db.execute(
                select(M.role, M.actual_cost, M.estimated_cost, M.currency)
                .where(M.conversation_id == c.id, M.role == "assistant")
            )).all()
            return dict(usage=await context_service.usage(adapter.config, rows) if adapter else None,
                        costSummary=summarize_costs(costs))
        if q.action == "rename":
            if not (q.title or "").strip():
                raise HTTPException(422)
            c.title, c.title_source = q.title.strip(), "MANUAL"
        elif q.action == "touch":
            c.last_used_at = now()
        else:
            run = await db.scalar(active.where(R.conversation_id == c.id).with_for_update())
            if run:
                await chat_run_service.cancel_locked(db, run)
                stopped = run.request_id
            await db.execute(delete(V).where(*pending, V.conversation_id == c.id))
            c.is_deleted, c.title = 1, ""
            for table in ("ai_tool_call","ai_model_call"):
                await db.execute(sql(f"DELETE FROM {table} WHERE chat_run_id IN (SELECT id FROM ai_chat_run WHERE conversation_id=:cid)"), {"cid":c.id})
            await db.execute(delete(M).where(M.conversation_id == c.id))
        result = {"id": str(c.id)}
    # Do not wait for the local worker while holding database locks.
    if stopped:
        await cancel_local(q.userId, stopped)
    return result
