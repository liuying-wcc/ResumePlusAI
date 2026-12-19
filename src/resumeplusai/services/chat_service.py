import asyncio
import logging
from functools import partial
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError

from ..core.config import settings
from ..core.enums import ChatRunStatus
from ..core.exceptions import ChatError
from ..llm.executor import ModelExecutor
from ..llm.factory import get_adapter
from ..schemas.chat import ChatRequest
from ..streaming.cancellation import cancel_local
from ..streaming.stream_writer import StreamWriter
from . import chat_run_service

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
            executor = await asyncio.to_thread(ModelExecutor, get_adapter(req.modelCode, settings), req.text)
            execution = await chat_run_service.prepare(req, executor.config)
            writer.feed.attach(req.userId, execution.request)
            writer.control.register(req.userId, execution.request)
            executor.history = execution.history
            log.info("prepared request=%s history=%s", execution.request, len(execution.history))
            await writer.ready(execution)

            call_id = str(uuid4())
            checkpoint = partial(chat_run_service.checkpoint, execution, executor.result, call_id)
            executor.req, executor.feed = req, writer.feed
            executor.initial_id, executor.checkpoint = call_id, checkpoint
            await checkpoint()  # callId 持久化后才允许请求模型
            log.info("model start request=%s model=%s", execution.request, req.modelCode)
            await writer.answer(execution.assistant, executor, checkpoint)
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
        status, detail = await chat_run_service.finish(execution, executor.result, call_id, error)
    finally:
        writer.control.release()

    log.info("finished request=%s status=%s error=%s", execution.request, status, error.code if error else None)
    if status == ChatRunStatus.SUCCEEDED:
        await writer.done(detail, executor)
    elif status == ChatRunStatus.CANCELLED:
        await writer.error(ChatError("CANCELLED", "生成已停止"), detail)
    else:
        await writer.error(error or ChatError("EXPIRED", "执行已超时"), detail)
