import asyncio
from time import monotonic
from uuid import uuid4

from ...core.contracts import ChatError, now
from .context import MAX_PARALLEL, Correction, ToolContext, create_client
from .registry import cache_key, registry
from .serializer import serialize


async def execute_tools(executor, call, checkpoint, remaining):
    result = executor.result
    requests = call["requests"]
    if len(requests) > remaining:
        raise ChatError("TOOL_LIMIT", "本轮工具调用次数已达上限，请缩小问题范围")
    # 非缓存工具即使参数相同也必须分别执行。
    keys = [cache_key(r) or ("call", r["id"]) for r in requests]
    if not executor.recovering and all(key in executor.cache for key in keys):
        raise ChatError("TOOL_LOOP", "重复读取没有获得新内容，已结束本轮")
    tasks = {}
    limit = asyncio.Semaphore(MAX_PARALLEL)
    records = []
    for r in requests:
        args = r["args"]
        title = "检查工具请求" if "error" in r else registry.get(r["name"]).title
        if callable(title):
            title = title(args)
        uid = str(uuid4())
        summary = {
            "callNo": call["call_no"],
            "toolCallId": uid,
            "title": title,
            "status": "RUNNING",
            "order": len(result.tools) + 1,
        }
        record = {
            "tool_call_id": uid,
            "provider_tool_call_id": r["id"],
            "model_call_id": call["call_id"],
            "tool_name": r["name"],
            "tool_index": summary["order"],
            "arguments": args,
            "result": None,
            "result_summary": summary,
            "status": "RUNNING",
            "started_at": now(),
            "finished_at": None,
            "duration_ms": None,
            "error_code": None,
        }
        result.tools.append(record)
        records.append(record)
    await checkpoint()
    for rec in records:
        executor.publish("tool_start", **rec["result_summary"])

    async def one(rec, key, request):
        started = monotonic()
        try:
            if "error" in request:
                data = Correction.for_error(**request["error"])
            else:
                if key not in executor.cache and key not in tasks:
                    tasks[key] = asyncio.create_task(
                        registry.get(request["name"]).invoke(ctx, request["args"])
                    )
                data = (
                    executor.cache[key] if key in executor.cache else await tasks[key]
                )
            if isinstance(data, Correction):
                payload, content = serialize(data.feedback)
                rec.update(status="FAILED", error_code=data.reason, result=payload)
                rec["result_summary"].update(reason=data.reason, title=data.title)
                executor.recovering = True
            else:
                payload, content = serialize(data)
                if registry.get(rec["tool_name"]).cacheable:
                    executor.cache[key] = data
                rec.update(status="SUCCEEDED", result=payload)
                if isinstance(payload.get("sections"), list):
                    rec["result_summary"]["sections"] = len(payload["sections"])
            return {
                "role": "tool",
                "content": content,
                "tool_call_id": rec["provider_tool_call_id"],
            }
        except ChatError:
            if rec["status"] == "RUNNING":
                rec.update(status="FAILED", error_code="TOOL_FAILED")
            raise
        except asyncio.CancelledError:
            rec.update(status="CANCELLED", error_code="CANCELLED")
            raise
        except Exception as exc:  # noqa: BLE001  每个工具异常都应落审计，不能透传私有原文
            status = "TIMED_OUT" if isinstance(exc, TimeoutError) else "FAILED"
            rec.update(status=status, error_code="TOOL_" + status)
            message = rec["result_summary"]["title"] + (
                "超时" if status == "TIMED_OUT" else "失败，请核对输入或稍后重试"
            )
            raise ChatError(rec["error_code"], message) from None
        finally:
            rec.update(
                duration_ms=round((monotonic() - started) * 1000), finished_at=now()
            )
            rec["result_summary"].update(
                status=rec["status"], durationMs=rec["duration_ms"]
            )
            kind = {"SUCCEEDED": "tool_end", "CANCELLED": "tool_cancelled"}.get(
                rec["status"], "tool_error"
            )
            executor.publish(kind, **rec["result_summary"])

    async with create_client() as client:
        ctx = ToolContext(executor, client, tasks, limit)
        parallel = all(
            "error" in r or registry.get(r["name"]).parallel for r in requests
        )
        jobs = list(zip(records, keys, requests, strict=True))
        try:
            if parallel:
                values = await asyncio.gather(
                    *(one(*job) for job in jobs), return_exceptions=True
                )
            else:
                # 写入会推进工作副本。依次执行，禁止跨写入复用旧的读取任务。
                values = []
                for job in jobs:
                    values.append(await one(*job))
                    tasks.clear()
        finally:
            for rec in records:
                if rec["status"] == "RUNNING":
                    rec.update(
                        status="CANCELLED", error_code="CANCELLED", finished_at=now()
                    )
                    rec["result_summary"].update(status="CANCELLED")
                    executor.publish("tool_cancelled", **rec["result_summary"])
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
    await checkpoint()
    for value in values:
        if isinstance(value, BaseException):
            raise value
    return values
