from ..core.contracts import RequestError, now
from ..core.db import Session
from ..core.settings import settings
from ..llm.pricing import summarize_costs
from ..mapper import (
    conversation_mapper,
    message_mapper,
    model_call_mapper,
    run_mapper,
    tool_call_mapper,
)
from ..schema.dto import Query
from . import context_service, message_service, run_service
from .model_service import configured
from .streaming import cancel_local


async def handle(q: Query):
    stopped = None
    async with Session.begin() as db:
        if q.action == "list":
            rows = await conversation_mapper.listing(db, q)
            run = await run_mapper.active(db, q.userId)
            return {
                "busy": bool(run),
                "items": [
                    {
                        "id": str(c.id),
                        "title": c.title,
                        "modelCode": c.model_code,
                        "running": bool(run and c.id == run.conversation_id),
                        "requestId": run.request_id
                        if run and c.id == run.conversation_id
                        else None,
                        "lastUsedAt": c.last_used_at.isoformat() + "Z",
                    }
                    for c in rows
                ],
            }
        c = await conversation_mapper.find(
            db, q, q.action in ("rename", "touch", "delete")
        )
        if not c:
            raise RequestError(404)
        if q.action == "messages":
            return await message_service.page(db, c.id, q.before)
        if q.action == "detail":
            models = await configured(q.userId, settings)
            code = q.modelCode or c.model_code
            if not q.modelCode and code in ("QWEN", "DEEPSEEK"):
                code = next((k for k, v in models.items() if v.provider == code), None)
            config = models.get(code)
            if q.modelCode and not config:
                raise RequestError(422, "模型未启用")
            rows = await message_mapper.history(db, c.id)
            costs = await message_mapper.costs(db, c.id)
            return {
                "usage": await context_service.usage(config, rows) if config else None,
                "costSummary": summarize_costs(costs),
            }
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
            c.is_deleted, c.title = 1, ""
            # 终态与敏感数据清理一起提交，防止进程退出后留下不可访问的正文。
            for mapper in (tool_call_mapper, model_call_mapper, message_mapper):
                await mapper.remove(db, q.id)
            await run_mapper.redact(db, q.id)
        result = {"id": str(c.id)}
    # Do not wait for the local worker while holding database locks.
    if stopped:
        await cancel_local(q.userId, stopped)
    return result
