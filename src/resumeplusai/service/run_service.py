import hashlib
from datetime import timedelta

from sqlalchemy.exc import IntegrityError

from ..core.contracts import (
    ACTIVE_RUNS,
    ChatError,
    ChatRunStatus,
    Execution,
    MessageStatus,
    ModelConfig,
    ModelResult,
    now,
)
from ..core.db import Session
from ..core.settings import settings
from ..llm import context as context_service
from ..mapper import message_mapper, resume_mapper, resume_version_mapper
from ..mapper import run_mapper as runs
from ..mapper.conversation_mapper import acquire_conversation
from ..schema.dto import ChatRequest
from . import message_service, version_service
from .message_service import terminal_detail


async def acquire(db, req):
    conversation = await acquire_conversation(db, req)
    if not conversation or req.conversationId and conversation.id != req.conversationId:
        raise ChatError("NOT_FOUND", "会话不可用")
    conversation.last_used_at = now()
    conversation.model_code = req.modelCode
    return conversation


class Replay(Exception):
    def __init__(self, run):
        self.payload = dict(
            requestId=run.request_id,
            conversationId=str(run.conversation_id),
            status=run.status,
            assistantMessageId=str(run.final_message_id)
            if run.final_message_id
            else None,
        )


def check(old, digest, cid):
    if old:
        if old.request_hash != digest or (cid and cid != old.conversation_id):
            raise ChatError("ID_CONFLICT", "请使用新的消息标识")
        raise Replay(old)


async def prepare(req: ChatRequest, config: ModelConfig) -> Execution:
    digest = hashlib.sha256(
        f"{req.resumeId}:{req.versionId}:{req.modelCode}:{req.text}".encode()
    ).hexdigest()
    try:
        async with Session.begin() as db:
            owner = await resume_mapper.lock(db, req.resumeId, req.userId)
            if not owner:
                raise ChatError("NOT_FOUND", "简历不存在")
            conversation = await acquire(db, req)
            check(await runs.duplicate(db, req), digest, req.conversationId)
            run = await runs.create(
                db,
                user_id=req.userId,
                conversation_id=conversation.id,
                request_id=str(req.requestId),
                client_message_id=req.clientMessageId,
                request_hash=digest,
                model_code=req.modelCode,
                status=ChatRunStatus.PREPARING,
                started_at=now(),
                active_until=now()
                + timedelta(seconds=settings.chat_timeout_seconds + 10),
            )
            rows = await message_mapper.history(db, conversation.id)
            await context_service.usage(config, rows, req.text)
            execution = await message_service.create_turn(
                db, conversation, run, req.text, config, rows
            )
            run.user_message_id = execution.user_message
            run.status = ChatRunStatus.RUNNING
            return execution
    except IntegrityError as exc:
        # 仅唯一键冲突可解释为重放或并发，其他约束错误不能伪装成用户占用。
        if not exc.orig.args or exc.orig.args[0] != 1062:
            raise
        async with Session() as db:
            check(await runs.duplicate(db, req), digest, req.conversationId)
        raise ChatError("BUSY", "已有回答正在生成") from None


async def checkpoint(execution: Execution, result: ModelResult, call_id: str):
    async with Session.begin() as db:
        run = await runs.lock(db, execution.run)
        if not run or run.status != ChatRunStatus.RUNNING:
            raise ChatError("CANCELLED", "执行已停止")
        if run.active_until <= now():
            raise ChatError("EXPIRED", "执行已超时")
        await message_service.checkpoint(db, execution, result, call_id)


async def _finish_locked(
    db,
    run,
    status: ChatRunStatus,
    code=None,
    result=None,
    call_id=None,
    assistant_id=None,
):
    """完成、失败、停止、过期共用此入口。锁顺序始终为执行行 → 消息行。"""
    if run.status not in ACTIVE_RUNS:
        return ChatRunStatus(run.status)

    timestamp = now()
    if run.active_until <= timestamp:
        status, code = ChatRunStatus.FAILED, "EXPIRED"
    message_status = {
        ChatRunStatus.SUCCEEDED: MessageStatus.COMPLETED,
        ChatRunStatus.CANCELLED: MessageStatus.CANCELLED,
        ChatRunStatus.FAILED: MessageStatus.FAILED,
    }[status]
    message_id = await message_service.complete(
        db,
        run.id,
        message_status,
        timestamp,
        result,
        call_id,
        assistant_id,
    )
    run.status, run.error_code, run.finished_at = status, code, timestamp
    if status == ChatRunStatus.SUCCEEDED:
        run.final_message_id = message_id
        run.context_message_ids = [str(run.user_message_id), str(message_id)]
    return status


async def finish(
    execution: Execution,
    result: ModelResult,
    call_id: str | None,
    error: ChatError | None,
):
    status = ChatRunStatus.SUCCEEDED
    if error:
        status = (
            ChatRunStatus.CANCELLED
            if error.code == "CANCELLED"
            else ChatRunStatus.FAILED
        )
    async with Session.begin() as db:
        # Lock resume before run, just like prepare and the Java write guard.
        candidate = result.candidate if not error else None
        if candidate:
            owner = await resume_mapper.owner(db, candidate["resume_id"])
        run = await runs.lock(db, execution.run)
        if not run:
            raise ChatError("NOT_FOUND", "执行记录不存在")
        publish = candidate and run.status in ACTIVE_RUNS and owner == run.user_id
        if candidate and not publish:
            status = ChatRunStatus.FAILED
        final = await _finish_locked(
            db,
            run,
            status,
            error.code if error else None,
            result,
            call_id,
            execution.assistant,
        )
        await db.flush()
        version = None
        if publish and final == ChatRunStatus.SUCCEEDED:
            version = await version_service.publish(db, candidate, result, run, owner)
        message = await message_mapper.refresh(db, execution.assistant)
    # 终态提交后再生成展示明细，展示异常不能回滚已保存的回答。
    detail = terminal_detail(message) if message else {}
    if version:
        detail["versionId"] = str(version.id)
    return final, detail


async def cancel_locked(db, run):
    return await _finish_locked(db, run, ChatRunStatus.CANCELLED, "CANCELLED")


async def cancel(uid: int, request_id: str) -> ChatRunStatus:
    async with Session.begin() as db:
        run = await runs.by_request(db, uid, request_id)
        if not run:
            raise ChatError("NOT_FOUND", "执行记录不存在")
        return await cancel_locked(db, run)


async def expire():
    async with Session.begin() as db:
        for run in await runs.expired(db):
            await _finish_locked(db, run, ChatRunStatus.FAILED, "EXPIRED")


async def recover(execution, uid):
    async with Session.begin() as db:
        run = await runs.by_request(db, uid, execution.request)
        if (
            not run
            or run.id != execution.run
            or run.conversation_id != execution.conversation
            or run.status in ACTIVE_RUNS
        ):
            raise ChatError("SAVE_FAILED", "无法确认回答已保存")
        message = await message_mapper.refresh(db, execution.assistant)
        if not message or message.chat_run_id != run.id or message.user_id != uid:
            raise ChatError("SAVE_FAILED", "无法确认回答已保存")
        detail = terminal_detail(message)
        if run.status == ChatRunStatus.SUCCEEDED:
            if (
                run.final_message_id != message.id
                or message.status != MessageStatus.COMPLETED
            ):
                raise ChatError("SAVE_FAILED", "无法确认回答已保存")
            version = await resume_version_mapper.by_request(db, uid, execution.request)
            if version:
                detail["versionId"] = str(version)
        return ChatRunStatus(run.status), detail
