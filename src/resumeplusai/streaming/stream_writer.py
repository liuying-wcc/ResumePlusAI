import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing

from fastapi import Request

from ..core.config import settings
from ..core.exceptions import ChatError
from ..llm.executor import ModelExecutor
from ..schemas.message import Execution
from ..services.context_service import used_tokens
from .cancellation import RunControl
from .generation_registry import Broadcast
from .events import event

log = logging.getLogger(__name__)


class StreamWriter:
    def __init__(self):
        self.control = RunControl()
        self.feed = Broadcast(self.control.cancel)

    async def _send(self, payload: str | None):
        self.feed.publish(payload)

    async def ready(self, execution: Execution):
        await self._send(event("start", requestId=execution.request, conversationId=str(execution.conversation)))
        await self._send(event("ready", userMessageId=str(execution.user_message)))

    async def replay(self, payload):
        await self._send(event("start", **payload))
        await self.error(ChatError("DUPLICATE", "消息已经提交，未重复调用"))

    async def error(self, error: ChatError, detail=None):
        await self._send(event("error", code=error.code, message=str(error), **(detail or {})))

    async def done(self, detail: dict, executor: ModelExecutor):
        if detail.get("versionId"):
            await self._send(event("resume_version", versionId=detail["versionId"]))
        usage = detail.get("usage") or {}
        if detail.get("modelCalls"):
            u = detail["modelCalls"][-1]["usage"]
            usage = dict(inputTokens=u["input_tokens"],outputTokens=u["output_tokens"],reasoningTokens=u["reasoning_tokens"])
        count = used_tokens(usage.get("inputTokens"), usage.get("outputTokens"), usage.get("reasoningTokens"))
        await self._send(event("done", **detail, contextTokens=count,
                               estimated=False, contextLimit=executor.config.limit))

    async def answer(self, message_id: int, executor: ModelExecutor, checkpoint: Callable[[], Awaitable[None]]):
        executor.message_id = message_id
        async def consume():
            async with aclosing(executor.stream()) as stream:
                async for delta in stream:
                    if delta.kind == "text":
                        self.feed.end_thinking(str(message_id), executor.result.calls[-1]["result"].thinking_duration_ms if executor.result.calls else None)
                    self.feed.publish(None, delta.text, str(message_id), delta.kind)

        reader = asyncio.create_task(consume())
        def progress():
            executor.thinking.tick()
            if hasattr(executor, "phase_clock"):
                executor.phase_clock.tick()
            result = executor.result
            return (result.length, len(result.thinking_content or ""), result.thinking_duration_ms,
                    result.metadata.snapshot())

        saved = progress()
        try:
            while not reader.done():
                done, _ = await asyncio.wait({reader}, timeout=settings.message_flush_interval_ms / 1000)
                if done:
                    break
                current = progress()
                if current != saved:
                    saved = current
                    await checkpoint()
            await reader
        finally:
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            self.feed.end_thinking(str(message_id), executor.result.calls[-1]["result"].thinking_duration_ms if executor.result.calls else None)

    async def _produce(self, operation: Callable[[], Awaitable[None]]):
        try:
            await operation()
        except Exception as exc:
            log.error("stream finalization failed type=%s", type(exc).__name__)
            await self.error(ChatError("SAVE_FAILED", "无法确认回答已保存"))
        finally:
            self.control.release()
            await self._send(None)

    def stream(self, request: Request, operation: Callable[[], Awaitable[None]]) -> AsyncIterator[str]:
        # RunControl retains this task even if the response iterator closes.
        self.control.start(self._produce(operation))
        self.feed.wait_for_subscriber()
        return self.feed.subscribe()
