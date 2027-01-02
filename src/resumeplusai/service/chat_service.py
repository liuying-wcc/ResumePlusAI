import asyncio
import logging
from functools import partial

from sqlalchemy.exc import SQLAlchemyError

from ..agent.policy import ExecutionPolicy
from ..agent.runner import AgentRunner
from ..core.contracts import ChatError
from ..core.db import Session
from ..core.settings import settings
from ..mapper import run_mapper
from ..schema.dto import ChatRequest
from . import context_service, run_service
from .model_service import get_config
from .resume_chat import ResumeChat
from .streaming import StreamWriter, cancel_local, event, running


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


def stream_chat(req: ChatRequest, request=None):
    writer = StreamWriter()
    return writer.stream(partial(execute, req, writer))


async def stop(uid: int, request_id: str):
    await cancel_local(uid, request_id)
    # 无本地任务、重复停止或本地提交失败时，均以数据库中的归属和终态为准。
    return await run_service.cancel(uid, request_id)


def _safe_error(exc):
    log.warning("chat failed type=%s", type(exc).__name__)
    if isinstance(exc, SQLAlchemyError):
        return ChatError("SAVE_FAILED", "无法保存本轮消息")
    return ChatError("AI_UNAVAILABLE", "对话服务暂不可用")


async def execute(req: ChatRequest, writer: StreamWriter):
    chat = ResumeChat(req, writer)
    policy = ExecutionPolicy(
        model_timeout_seconds=settings.model_timeout_seconds,
        run_timeout_seconds=settings.chat_timeout_seconds,
        flush_interval_ms=settings.message_flush_interval_ms,
    )
    runner = AgentRunner(policy)
    try:
        config = await get_config(req.modelCode, req.userId, settings)
        decision = await chat.classify(config)
        if decision.intent == "OUT_OF_SCOPE":
            execution, detail = await chat.short_circuit_refusal(config, policy)
            try:
                count = await context_service.saved_tokens(
                    config, execution.conversation, req
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("context estimate failed type=%s", type(exc).__name__)
                count = None
            return await writer.done(detail, config.limit, count)
        result = await runner.run(
            config, prepare=chat.prepare, finish=chat.finish, error_handler=_safe_error
        )
    except run_service.Replay as replay:
        return await writer.replay(replay.payload)
    except asyncio.CancelledError:
        return await writer.error(ChatError("CANCELLED", "生成已停止"))
    except TimeoutError:
        return await writer.error(ChatError("CHAT_TIMEOUT", "本轮对话超时"))
    except ChatError as exc:
        return await writer.error(exc)
    except Exception as exc:  # noqa: BLE001
        return await writer.error(_safe_error(exc))

    if result.error:
        return await writer.error(result.error, result.detail)
    try:
        count = await context_service.saved_tokens(
            config, result.execution.conversation, req
        )
    except Exception as exc:  # noqa: BLE001  估算失败不能改变已提交的终态
        log.warning("context estimate failed type=%s", type(exc).__name__)
        count = None
    await writer.done(result.detail, config.limit, count)
