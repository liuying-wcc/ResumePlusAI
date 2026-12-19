import hashlib
from sqlalchemy import text, select, func, table, column, update
from datetime import timedelta

from sqlalchemy.exc import IntegrityError

from ..core.config import settings
from ..core.enums import ACTIVE_RUNS, ChatRunStatus, MessageStatus
from ..core.exceptions import ChatError
from ..database.base import now
from ..database.session import Session
from ..repositories import chat_run_repository as runs
from ..schemas.chat import ChatRequest
from ..schemas.message import Execution
from ..schemas.model import ModelConfig, ModelResult
from ..models.ai_message import AiMessage
from ..models.resume_version import ResumeVersion
from .message_detail_service import terminal_detail
from . import context_service, conversation_service, message_service


_resume = table("resume", column("id"), column("user_id"), column("ai_version_seq"), column("update_time"))


class Replay(Exception):
    def __init__(self, run):
        self.payload = dict(requestId=run.request_id, conversationId=str(run.conversation_id),
                            status=run.status, assistantMessageId=str(run.final_message_id) if run.final_message_id else None)


def check(old, digest, cid):
    if old:
        if old.request_hash != digest or (cid and cid != old.conversation_id):
            raise ChatError("ID_CONFLICT", "请使用新的消息标识")
        raise Replay(old)


async def prepare(req: ChatRequest, config: ModelConfig) -> Execution:
    digest = hashlib.sha256(f"{req.resumeId}:{req.versionId}:{req.modelCode}:{req.text}".encode()).hexdigest()
    try:
        async with Session.begin() as db:
            owner = await db.scalar(text("SELECT id FROM resume WHERE id=:rid AND user_id=:uid AND is_deleted=0 FOR UPDATE"),
                                    {"rid": req.resumeId, "uid": req.userId})
            if not owner:
                raise ChatError("NOT_FOUND", "简历不存在")
            conversation = await conversation_service.acquire(db, req)
            check(await runs.duplicate(db, req), digest, req.conversationId)
            run = await runs.create(
                db, user_id=req.userId, conversation_id=conversation.id, request_id=str(req.requestId),
                client_message_id=req.clientMessageId, request_hash=digest, model_code=req.modelCode,
                status=ChatRunStatus.PREPARING, started_at=now(),
                active_until=now() + timedelta(seconds=settings.chat_timeout_seconds + 10),
            )
            rows = await context_service.history(db, conversation.id)
            await context_service.usage(config, rows, req.text)
            execution = await message_service.create_turn(db, conversation, run, req.text, config, rows)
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


async def _finish_locked(db, run, status: ChatRunStatus, code=None, result=None, call_id=None, assistant_id=None):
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
        db, run.id, message_status, timestamp, result, call_id, assistant_id,
    )
    run.status, run.error_code, run.finished_at = status, code, timestamp
    if status == ChatRunStatus.SUCCEEDED:
        run.final_message_id = message_id
        run.context_message_ids = [str(run.user_message_id), str(message_id)]
    return status


async def finish(execution: Execution, result: ModelResult, call_id: str | None, error: ChatError | None):
    status = ChatRunStatus.SUCCEEDED
    if error:
        status = ChatRunStatus.CANCELLED if error.code == "CANCELLED" else ChatRunStatus.FAILED
    async with Session.begin() as db:
        # Lock resume before run, just like prepare and the Java write guard.
        candidate = result.candidate if not error else None
        if candidate:
            owner = await db.scalar(text("SELECT user_id FROM resume WHERE id=:id AND is_deleted=0 FOR UPDATE"),
                                    {"id": candidate["resume_id"]})
        run = await runs.lock(db, execution.run)
        if not run:
            raise ChatError("NOT_FOUND", "执行记录不存在")
        publish = candidate and run.status in ACTIVE_RUNS and owner == run.user_id
        if candidate and not publish:
            status = ChatRunStatus.FAILED
        final = await _finish_locked(db, run, status, error.code if error else None, result, call_id, execution.assistant)
        await db.flush()
        version = None
        if publish and final == ChatRunStatus.SUCCEEDED:
            rid = candidate["resume_id"]
            # The resume lock above serializes allocation with deletes and other conversations.
            counter = await db.scalar(select(_resume.c.ai_version_seq).where(_resume.c.id == rid))
            maximum = await db.scalar(select(func.max(ResumeVersion.version_no)).where(
                ResumeVersion.resume_id == rid))
            last = max(counter or 0, maximum or 0)
            if last == 0:
                # The resume row is locked. Save the verified original once, in the same
                # transaction as the first successful candidate and assistant message.
                original = result.original_document
                if not original or not original.get("content") or original == candidate["document_json"]:
                    raise ChatError("SAVE_FAILED", "未能确认修改前的原始简历，未生成版本")
                db.add(ResumeVersion(
                    resume_id=candidate["resume_id"], user_id=run.user_id, version_no=1,
                    request_id=f"original:{candidate['resume_id']}", summary="原始简历",
                    document_json=original, base_hash=candidate["base_hash"], is_adopted=False,
                ))
                await db.flush()
                last = 1
            version = ResumeVersion(**candidate, request_id=run.request_id, user_id=run.user_id,
                                    conversation_id=run.conversation_id, is_adopted=False, version_no=last + 1)
            await db.execute(update(_resume).where(_resume.c.id == rid, _resume.c.user_id == owner)
                             .values(ai_version_seq=last + 1, update_time=_resume.c.update_time))
            db.add(version)
            await db.flush()
        message = await db.get(AiMessage, execution.assistant, populate_existing=True)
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
