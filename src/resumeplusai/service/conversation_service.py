from ..core.contracts import RequestError, now
from ..core.db import Session
from ..core.settings import settings
from ..llm import context as context_service
from ..llm.pricing import summarize_costs
from ..mapper import (
    conversation_mapper,
    message_mapper,
    model_call_mapper,
    resume_mapper,
    resume_version_mapper,
    run_mapper,
    tool_call_mapper,
)
from ..schema.dto import Query
from . import message_service, run_service
from .model_service import configured
from .streaming import cancel_local


async def handle(q: Query):
    stopped = None
    async with Session.begin() as db:
        if q.action == "list":
            rows = await conversation_mapper.listing(db, q)
            counts = await resume_version_mapper.counts(db, q)
            run = await run_mapper.active(db, q.userId)
            return dict(
                busy=bool(run),
                items=[
                    dict(
                        id=str(c.id),
                        title=c.title,
                        modelCode=c.model_code,
                        pendingVersions=counts.get(c.id, 0),
                        running=bool(run and c.id == run.conversation_id),
                        requestId=run.request_id
                        if run and c.id == run.conversation_id
                        else None,
                        lastUsedAt=c.last_used_at.isoformat() + "Z",
                    )
                    for c in rows
                ],
            )
        if q.action == "delete":
            # Use the same resume -> conversation -> run order as creation and publication.
            if not await resume_mapper.lock(db, q.resumeId, q.userId):
                raise RequestError(404)
        c = await conversation_mapper.find(
            db, q, q.action in ("rename", "touch", "delete")
        )
        if not c:
            raise RequestError(404)
        if q.action == "messages":
            return await message_service.page(db, c.id, q.before)
        if q.action == "detail":
            models = configured(settings)
            code = q.modelCode or c.model_code
            if not q.modelCode and code in ("QWEN", "DEEPSEEK"):
                code = next((k for k, v in models.items() if v.provider == code), None)
            config = models.get(code)
            if q.modelCode and not config:
                raise RequestError(422, "模型未启用")
            rows = await message_mapper.history(db, c.id)
            costs = await message_mapper.costs(db, c.id)
            return dict(
                usage=await context_service.usage(config, rows) if config else None,
                costSummary=summarize_costs(costs),
            )
        if q.action == "rename":
            if not (q.title or "").strip():
                raise RequestError(422)
            c.title, c.title_source = q.title.strip(), "MANUAL"
        elif q.action == "touch":
            c.last_used_at = now()
        else:
            run = await run_mapper.active(db, q.userId, c.id)
            if run:
                await run_service.cancel_locked(db, run)
                stopped = run.request_id
            await resume_version_mapper.remove(db, q)
            c.is_deleted, c.title = 1, ""
            for mapper in (tool_call_mapper, model_call_mapper, message_mapper):
                await mapper.remove(db, c.id)
        result = {"id": str(c.id)}
    # Do not wait for the local worker while holding database locks.
    if stopped:
        await cancel_local(q.userId, stopped)
    return result
