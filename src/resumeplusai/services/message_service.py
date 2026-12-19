from .call_ledger import persist, close_pending
from ..core.enums import MessageRole, MessageStatus
from ..core.exceptions import ChatError
from ..prompts.chat_prompt import SYSTEM_PROMPT
from ..repositories import message_repository as messages
from ..schemas.message import Execution
from ..schemas.model import ModelConfig, ModelResult


async def create_turn(db, conversation, run, text: str, config: ModelConfig, rows) -> Execution:
    system = await messages.add(db, conversation, run, MessageRole.SYSTEM, SYSTEM_PROMPT)
    user = await messages.add(db, conversation, run, MessageRole.USER, text)
    answer = await messages.add(
        db, conversation, run, MessageRole.ASSISTANT, "", model=config.model, provider=config.provider,
        request_params={"maxTokens": config.output, "provider": config.provider, "modelCode": config.code, "modelName": config.name, "attemptNo": 1},
        input_message_ids=[str(system.id), *(str(r.id) for r in rows), str(user.id)],
    )
    return Execution(run.request_id, conversation.id, run.id, user.id, answer.id, rows)


def snapshot(message, result: ModelResult, call_id: str):
    if message.call_id and message.call_id != call_id:
        raise ChatError("CALL_CONFLICT", "模型调用标识不一致")
    message.content = result.content
    meta = result.metadata
    message.details = meta.snapshot()
    message.provider_request_id = meta.provider_request_id
    message.finish_reason = meta.finish_reason[:64] if meta.finish_reason else None
    if meta.usage is not None:
        usage = meta.usage
        inputs = usage.input_token_details or {}
        outputs = usage.output_token_details or {}
        message.input_tokens = usage.input_tokens
        message.output_tokens = usage.output_tokens
        message.cache_read_tokens = inputs.get("cache_read")
        message.cache_write_tokens = inputs.get("cache_creation")
        message.reasoning_tokens = outputs.get("reasoning")
    message.estimated_cost = result.estimated_cost
    message.actual_cost = result.actual_cost
    message.currency = result.currency
    message.pricing_snapshot = result.pricing_snapshot
    message.thinking_content = result.thinking_content or None
    message.thinking_duration_ms = result.thinking_duration_ms if message.thinking_content else None
    message.call_id = call_id


async def checkpoint(db, execution: Execution, result: ModelResult, call_id: str):
    message = await messages.assistant(db, execution.run, execution.assistant)
    if not message or message.id != execution.assistant or not call_id:
        raise ChatError("CALL_CONFLICT", "消息和模型调用标识不匹配")
    snapshot(message, result, call_id)
    await persist(db, message, result)
    message.status = MessageStatus.STREAMING


async def complete(db, run_id, status: MessageStatus, finished_at, result=None, call_id=None, message_id=None):
    """调用方已锁定活跃执行。孤立执行只保留最后一次成功保存的快照。"""
    message = await messages.assistant(db, run_id, message_id)
    if not message:
        if status == MessageStatus.COMPLETED:
            raise ChatError("SAVE_FAILED", "回答记录不存在")
        return None

    if result is not None and call_id is not None:
        snapshot(message, result, call_id)
        await persist(db, message, result)
    if status != MessageStatus.COMPLETED:
        await close_pending(db,run_id,status.value)
        detail = message.details or {}
        for key in ("tools","modelCalls"):
            for item in detail.get(key,[]):
                if item["status"]=="RUNNING":
                    item["status"]=status.value
        if detail:
            from sqlalchemy.orm.attributes import flag_modified
            flag_modified(message,"details")

    message.status = status
    message.completed_at = finished_at
    return message.id
