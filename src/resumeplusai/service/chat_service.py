import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from functools import partial
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError

from ..agent.executor import ModelExecutor
from ..agent.ledger import Checkpoints
from ..core.contracts import ChatError, ChatRunStatus
from ..core.db import Session
from ..core.settings import settings
from ..mapper import run_mapper
from ..schema.dto import ChatRequest
from ..service.model_service import get_config
from ..service.streaming import StreamWriter, cancel_local
from . import run_service as chat_run_service
from .streaming import event, running


async def attach(request_id, q):
    async with Session() as db:
        if not await run_mapper.owned_request(db, request_id, q):
            return None
    feed = running.get((q.userId, request_id))
    if (
        feed is None
        or q.offset > feed.length
        or q.thinkingOffset > feed.thinking_length
    ):
        return iter([event("error", code="REFRESH_HISTORY", message="请同步最新回答")])
    return feed.subscribe(q.offset, q.thinkingOffset)


log = logging.getLogger(__name__)


def stream_chat(req: ChatRequest, request):
    writer = StreamWriter()
    return writer.stream(request, partial(execute, req, writer))


async def stop(uid: int, request_id: str):
    await cancel_local(uid, request_id)
    # 无本地任务、重复停止或本地提交失败时，均以数据库中的归属和终态为准。
    return await chat_run_service.cancel(uid, request_id)


async def execute(req: ChatRequest, writer: StreamWriter):
    execution = None
    call_id = None
    error = None
    try:
        async with asyncio.timeout(settings.chat_timeout_seconds):
            executor = await asyncio.to_thread(
                ModelExecutor, get_config(req.modelCode, settings), req.text
            )
            execution = await chat_run_service.prepare(req, executor.config)
            writer.feed.attach(req.userId, execution.request)
            writer.control.register(req.userId, execution.request)
            log.info(
                "prepared request=%s history=%s",
                execution.request,
                len(execution.history),
            )
            await writer.ready(execution)

            call_id = str(uuid4())
            checkpoint = Checkpoints(
                executor.result,
                partial(chat_run_service.checkpoint, execution, call_id=call_id),
            )
            executor.bind(req, execution, writer.feed, call_id, checkpoint)
            await checkpoint()  # callId 持久化后才允许请求模型
            log.info(
                "model start request=%s model=%s", execution.request, req.modelCode
            )
            await answer(writer, execution.assistant, executor, checkpoint)
    except chat_run_service.Replay as replay:
        await writer.replay(replay.payload)
        return
    except asyncio.CancelledError:
        error = ChatError("CANCELLED", "生成已停止")
    except TimeoutError:
        error = ChatError("CHAT_TIMEOUT", "本轮对话超时")
    except ChatError as exc:
        error = exc
    except SQLAlchemyError:
        log.error("storage failed request=%s", req.requestId)
        error = ChatError("SAVE_FAILED", "无法保存本轮消息")
    except Exception as exc:
        log.warning("chat failed request=%s type=%s", req.requestId, type(exc).__name__)
        error = ChatError("AI_UNAVAILABLE", "对话服务暂不可用")

    if error:
        log.warning("chat interrupted request=%s code=%s", req.requestId, error.code)
    if execution is None:
        await writer.error(error)
        return

    writer.control.begin_finalization()
    try:
        status, detail = await chat_run_service.finish(
            execution, executor.result, call_id, error
        )
    except SQLAlchemyError:
        # A disconnect after COMMIT can leave the outcome unknown. Never retry writes.
        status, detail = await chat_run_service.recover(execution, req.userId)
    finally:
        writer.control.release()

    log.info(
        "finished request=%s status=%s error=%s",
        execution.request,
        status,
        error.code if error else None,
    )
    if status == ChatRunStatus.SUCCEEDED:
        await writer.done(detail, executor.config.limit)
    elif status == ChatRunStatus.CANCELLED:
        await writer.error(ChatError("CANCELLED", "生成已停止"), detail)
    else:
        await writer.error(error or ChatError("EXPIRED", "执行已超时"), detail)


async def answer(
    writer: StreamWriter,
    message_id: int,
    executor: ModelExecutor,
    checkpoint: Callable[[], Awaitable[None]],
):

    async def consume():
        async with aclosing(executor.stream()) as stream:
            async for delta in stream:
                if delta.kind == "text":
                    writer.feed.end_thinking(
                        str(message_id),
                        executor.result.calls[-1]["result"].thinking_duration_ms
                        if executor.result.calls
                        else None,
                    )
                writer.feed.publish(None, delta.text, str(message_id), delta.kind)

    reader = asyncio.create_task(consume())

    def progress():
        executor.thinking.tick()
        if hasattr(executor, "phase_clock"):
            executor.phase_clock.tick()
        result = executor.result
        return (
            result.length,
            len(result.thinking_content or ""),
            result.thinking_duration_ms,
            result.metadata.snapshot(),
        )

    saved = progress()
    try:
        while not reader.done():
            done, _ = await asyncio.wait(
                {reader}, timeout=settings.message_flush_interval_ms / 1000
            )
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
        writer.feed.end_thinking(
            str(message_id),
            executor.result.calls[-1]["result"].thinking_duration_ms
            if executor.result.calls
            else None,
        )
