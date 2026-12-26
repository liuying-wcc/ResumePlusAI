"""调度一个模型响应中的工具请求，按请求顺序交付完整的回执。"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from time import monotonic

from ...core.contracts import ChatError, now
from .context import MAX_PARALLEL, Correction, ToolContext
from .contracts import ToolCall, ToolOutcome, ToolRequest
from .registry import ToolRegistry, registry
from .serializer import serialize


def _duplicate(request: ToolRequest, first_id: str) -> ToolOutcome:
    # 只引用原请求，不复制工具正文。
    data = {
        "success": False,
        "retryable": False,
        "error": {"code": "DUPLICATE_REQUEST", "sameAs": first_id},
    }
    return ToolOutcome(
        request.id,
        "SKIPPED",
        json.dumps(
            {"schema": {}, "data": data}, ensure_ascii=False, separators=(",", ":")
        ),
        data,
        "DUPLICATE_REQUEST",
        {"reason": "DUPLICATE_REQUEST", "title": "跳过重复读取"},
    )


class ToolExecutor:
    def __init__(
        self,
        dependencies: Mapping[type, object],
        publish: Callable,
        checkpoint: Callable[[], Awaitable[None]],
        *,
        tools: ToolRegistry | None = None,
        max_parallel: int = MAX_PARALLEL,
    ):
        self.tools = registry if tools is None else tools
        self.context = ToolContext(dependencies, asyncio.Semaphore(max_parallel))
        self.max_parallel = max_parallel
        self.publish = publish
        self.checkpoint = checkpoint

    def _duplicates(self, requests: list[ToolRequest]) -> dict[str, str]:
        first = {}
        duplicates = {}
        for request in requests:
            if request.error or not self.tools.get(request.name).read_only:
                # 写入会改变后续读取的语义。
                first.clear()
                continue
            key = request.name, json.dumps(request.args, sort_keys=True)
            if key in first:
                duplicates[request.id] = first[key]
            else:
                first[key] = request.id
        return duplicates

    async def execute(
        self,
        requests: list[ToolRequest],
        call_id: str,
        call_no: int,
        records: list[ToolCall],
        *,
        repeats: dict[str, str] | None = None,
    ) -> list[ToolOutcome]:
        duplicates = self._duplicates(requests) | (repeats or {})
        parallel = all(
            r.error
            or (self.tools.get(r.name).read_only and self.tools.get(r.name).parallel)
            for r in requests
        )
        # 串行调用逐个提交 RUNNING，未启动的回执保留 NOT_STARTED。
        size = self.max_parallel if parallel else 1
        outcomes = []
        skip = False
        for offset in range(0, len(requests), size):
            group = requests[offset : offset + size]
            calls = []
            for request in group:
                title = (
                    "检查工具请求"
                    if request.error
                    else self.tools.get(request.name).title
                )
                if callable(title):
                    title = title(request.args)
                calls.append(
                    ToolCall(
                        request, call_id, call_no, len(records) + len(calls) + 1, title
                    )
                )
            records.extend(calls)
            if skip:
                call = calls[0]
                reason = "PREVIOUS_TOOL_FAILED"
                feedback = Correction.for_error(
                    reason, "前序调用失败，本项未执行。请根据已执行结果调整请求。"
                )
                data, content = serialize(feedback.feedback)
                call.outcome = ToolOutcome(
                    call.request.id,
                    "SKIPPED",
                    content,
                    data,
                    reason,
                    {"reason": reason, "title": "前序失败，已跳过"},
                )
                call.finished_at = now()
                outcomes.append(call.outcome)
                self.publish("tool_error", **call.result_summary)
                await self.checkpoint()
                continue
            try:
                await self.checkpoint()
                for call in calls:
                    self.publish("tool_start", **call.result_summary)
                # gather 的结果顺序与输入相同，事件则按实际完成顺序发布。
                values = await asyncio.gather(
                    *(self._run(c, duplicates.get(c.request.id)) for c in calls),
                    return_exceptions=True,
                )
            finally:
                for call in calls:
                    if call.outcome is None:
                        call.outcome = ToolOutcome(
                            call.request.id, "CANCELLED", error_code="CANCELLED"
                        )
                        call.finished_at = now()
            for value in values:
                if isinstance(value, BaseException):
                    raise value
                outcomes.append(value)
                if not parallel and value.status == "FAILED":
                    skip = True
        return outcomes

    async def _invoke(self, request: ToolRequest, duplicate: str | None) -> ToolOutcome:
        if duplicate:
            return _duplicate(request, duplicate)
        if not request.error:
            definition = self.tools.get(request.name)
            result = await definition.invoke(self.context, request.args)
            if not isinstance(result, Correction):
                data, content = serialize(result)
                summary = definition.summary(result) if definition.summary else {}
                return ToolOutcome(
                    request.id, "SUCCEEDED", content, data, summary=summary
                )
        else:
            result = Correction.for_error(**request.error)
        data, content = serialize(result.feedback)
        return ToolOutcome(
            request.id,
            "FAILED",
            content,
            data,
            result.reason,
            {"reason": result.reason, "title": result.title},
        )

    async def _run(self, call: ToolCall, duplicate: str | None) -> ToolOutcome:
        started = monotonic()
        try:
            call.outcome = await self._invoke(call.request, duplicate)
            return call.outcome
        except asyncio.CancelledError:
            call.outcome = ToolOutcome(
                call.request.id, "CANCELLED", error_code="CANCELLED"
            )
            raise
        except ChatError as exc:
            call.outcome = ToolOutcome(call.request.id, "FAILED", error_code=exc.code)
            raise
        except Exception as exc:  # noqa: BLE001  不透传内部服务及校验异常中的原文
            timed_out = isinstance(exc, TimeoutError)
            status = "TIMED_OUT" if timed_out else "FAILED"
            code = "TOOL_" + status
            call.outcome = ToolOutcome(call.request.id, status, error_code=code)
            message = call.title + (
                "超时" if timed_out else "失败，请核对输入或稍后重试"
            )
            raise ChatError(code, message) from None
        finally:
            call.finished_at = now()
            call.duration_ms = round((monotonic() - started) * 1000)
            kind = {"SUCCEEDED": "tool_end", "CANCELLED": "tool_cancelled"}.get(
                call.status, "tool_error"
            )
            self.publish(kind, **call.result_summary)
            # 快工具完成后立即保存，不能等待同批长耗时调用。
            await self.checkpoint()
