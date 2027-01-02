import hashlib
from dataclasses import asdict
from datetime import timedelta

from sqlalchemy.exc import IntegrityError

from ..agent.checkpoint import ProgressSnapshot
from ..agent.policy import ExecutionPolicy
from ..core.contracts import (
    ACTIVE_RUNS,
    ChatError,
    ChatRunStatus,
    Execution,
    MessageStatus,
    ModelConfig,
    now,
)
from ..core.db import Session
from ..llm.schema_adapter import adapt_tools
from ..mapper import message_mapper
from ..mapper import run_mapper as runs
from ..mapper.conversation_mapper import acquire_conversation
from ..schema.dto import RunRequest
from . import context_service, message_service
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
        self.payload = {
            "requestId": run.request_id,
            "conversationId": str(run.conversation_id)
            if run.conversation_id is not None
            else None,
            "status": run.status,
            "assistantMessageId": str(run.final_message_id)
            if run.final_message_id
            else None,
        }


def check(old, digest, cid):
    if old:
        if old.request_hash != digest or (cid and cid != old.conversation_id):
            raise ChatError("ID_CONFLICT", "请使用新的消息标识")
        raise Replay(old)


async def prepare(
    req: RunRequest,
    config: ModelConfig,
    policy=None,
    *,
    tools,
    prompt: str,
    standalone=False,
) -> Execution:
    policy = policy or ExecutionPolicy()
    schemas = adapt_tools(config, tools.schemas())
    digest = hashlib.sha256(
        req.model_dump_json(
            exclude={"requestId", "clientMessageId", "conversationId"}
        ).encode()
    ).hexdigest()
    try:
        async with Session.begin() as db:
            conversation = None if standalone else await acquire(db, req)
            cid = conversation.id if conversation else None
            check(await runs.duplicate(db, req), digest, req.conversationId)
            run = await runs.create(
                db,
                user_id=req.userId,
                conversation_id=cid,
                run_config={
                    "policy": asdict(policy),
                    "tools": schemas,
                    "allowReadProfile": bool(getattr(req, "allowReadProfile", False)),
                },
                request_id=str(req.requestId),
                client_message_id=req.clientMessageId,
                request_hash=digest,
                model_code=req.modelCode,
                status=ChatRunStatus.PREPARING,
                started_at=now(),
                active_until=now() + timedelta(seconds=policy.run_timeout_seconds + 10),
            )
            rows = await message_mapper.history(db, cid)
            budget, selected = await context_service.prepare(
                config,
                rows,
                req,
                policy.context_threshold,
                schemas=schemas,
                prompt=prompt,
            )
            execution = await message_service.create_turn(
                db, conversation, run, req.text, config, selected, prompt
            )
            execution.history_tokens = budget.tokens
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


async def save_references(execution: Execution, labels: list[str]):
    async with Session.begin() as db:
        run = await runs.lock(db, execution.run)
        if not run or run.status != ChatRunStatus.RUNNING:
            raise ChatError("CANCELLED", "执行已停止")
        await message_mapper.record_references(db, execution.user_message, labels)


async def checkpoint(execution: Execution, result: ProgressSnapshot, call_id: str):
    async with Session.begin() as db:
        run = await runs.lock(db, execution.run)
        if not run or run.status != ChatRunStatus.RUNNING:
            raise ChatError("CANCELLED", "执行已停止")
        if run.active_until <= now():
            raise ChatError("EXPIRED", "执行已超时")
        await message_service.checkpoint(db, execution, result, call_id)


async def load_progress(execution: Execution):
    """根据服务端创建的执行标识，读取最近一次提交的展示进度。"""
    async with Session() as db:
        message = await message_mapper.refresh(db, execution.assistant)
        if (
            not message
            or message.run_id != execution.run
            or message.conversation_id != execution.conversation
        ):
            raise ChatError("NOT_FOUND", "执行记录不存在")
        return message_service.display_message(message, execution.request)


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
    if run.active_until <= timestamp and code != "SERVICE_INTERRUPTED":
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
    return status


async def complete_static_reply(execution: Execution, content: str) -> dict:
    """越界请求确定性拒答落库：不发起主模型调用（0 计费、0 越狱面），正常闭环会话与消息记录。"""
    async with Session.begin() as db:
        run = await runs.lock(db, execution.run)
        if not run or run.status not in ACTIVE_RUNS:
            raise ChatError("CANCELLED", "执行已停止")
        message = await message_mapper.assistant(db, run.id, execution.assistant)
        if not message:
            raise ChatError("SAVE_FAILED", "回答记录不存在")
        timestamp = now()
        message.content = content
        message.status = MessageStatus.COMPLETED
        message.completed_at = timestamp
        run.status = ChatRunStatus.SUCCEEDED
        run.final_message_id = message.id
        run.finished_at = timestamp
        await db.flush()
        refreshed = await message_mapper.refresh(db, execution.assistant)
    return terminal_detail(refreshed) if refreshed else {}


async def finish(
    execution: Execution,
    progress: ProgressSnapshot | None,
    call_id: str | None,
    error: ChatError | None,
    req: RunRequest,
):
    async with Session.begin() as db:
        run = await runs.lock(db, execution.run)
        if not run:
            raise ChatError("NOT_FOUND", "执行记录不存在")
        status = ChatRunStatus.SUCCEEDED
        if error:
            status = (
                ChatRunStatus.CANCELLED
                if error.code == "CANCELLED"
                else ChatRunStatus.FAILED
            )
        final = await _finish_locked(
            db,
            run,
            status,
            error.code if error else None,
            progress,
            call_id,
            execution.assistant,
        )
        await db.flush()
        message = await message_mapper.refresh(db, execution.assistant)
    # 终态提交后再生成展示明细，展示异常不能回滚已保存的回答。
    detail = terminal_detail(message) if message else {}
    return final, detail, run.error_code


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


async def recover(execution, req: RunRequest):
    uid = req.userId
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
        if not message or message.run_id != run.id or message.user_id != uid:
            raise ChatError("SAVE_FAILED", "无法确认回答已保存")
        detail = terminal_detail(message)
        if run.status == ChatRunStatus.SUCCEEDED and (
            run.final_message_id != message.id
            or message.status != MessageStatus.COMPLETED
        ):
            raise ChatError("SAVE_FAILED", "无法确认回答已保存")
        return ChatRunStatus(run.status), detail, run.error_code


async def interrupt_orphans():
    async with Session.begin() as db:
        for run in await runs.interrupted(db):
            await _finish_locked(db, run, ChatRunStatus.FAILED, "SERVICE_INTERRUPTED")
