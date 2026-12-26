from decimal import Decimal

from ..agent.checkpoint import ProgressSnapshot
from ..core.contracts import (
    ChatError,
    Execution,
    MessageRole,
    MessageStatus,
    ModelConfig,
    now,
)
from ..llm.catalog import display_name
from ..mapper import message_mapper as messages
from ..mapper import model_call_mapper, tool_call_mapper
from ..schema.model import AiMessage as M
from ..schema.vo import (
    DisplayMessage,
    MessageCost,
    MessagePage,
    MessageUsage,
    public_tool_summary,
)


async def close_pending(db, run_id, state):
    await model_call_mapper.close_pending(db, run_id, state)
    await tool_call_mapper.close_pending(db, run_id, state)


def usage_of(result):
    usage = result.metadata.usage
    inputs = usage.input_token_details or {} if usage else {}
    outputs = usage.output_token_details or {} if usage else {}
    return {
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "cache_read_tokens": inputs.get("cache_read"),
        "cache_write_tokens": inputs.get("cache_creation"),
        "reasoning_tokens": outputs.get("reasoning"),
    }


def totals(values):
    return None if None in values else sum(values)


def set_summary(items, sequence, summary):
    """序号从 1 开始。并行工具可乱序完成，展示仍按初次请求顺序。"""
    if sequence == len(items) + 1:
        items.append(summary)
    else:
        items[sequence - 1] = summary


async def persist(db, message, result: ProgressSnapshot):
    """与消息快照在同一个短事务中保存调用增量和完整展示摘要。"""
    previous = message.details or {}
    models = list(previous.get("modelCalls", []))
    tools = list(previous.get("tools", []))
    for call in result.model_calls:
        item = call["result"]
        usage = usage_of(item)
        cost = MessageCost(
            estimatedCost=item.estimated_cost,
            actualCost=item.actual_cost,
            currency=item.currency,
            pricingSnapshot=item.pricing_snapshot,
        )
        set_summary(
            models,
            call["call_no"],
            {
                "callNo": call["call_no"],
                "textLength": item.length,
                "thinkingLength": len(item.thinking_content or ""),
                "thinkingDurationMs": item.thinking_duration_ms,
                "status": call["status"],
                "usage": usage,
                "cost": cost.model_dump(mode="json"),
            },
        )
        mid = await messages.model_segment(db, message, call)
        await model_call_mapper.upsert(
            db,
            {
                **usage,
                "run_id": message.run_id,
                "assistant_message_id": mid,
                **{
                    k: call[k]
                    for k in (
                        "call_no",
                        "call_id",
                        "status",
                        "error_code",
                        "started_at",
                        "finished_at",
                    )
                },
                "provider": message.provider,
                "model": message.model,
                "model_code": message.request_params["modelCode"],
                "provider_request_id": item.metadata.provider_request_id,
                "finish_reason": item.metadata.finish_reason,
                "estimated_cost": item.estimated_cost,
                "actual_cost": item.actual_cost,
                "currency": item.currency,
                "pricing_snapshot": item.pricing_snapshot,
                "detail": {
                    "inputs": await messages.input_ids(db, message, call),
                    "metadata": item.metadata.snapshot(),
                    "finalOnly": call["final_only"],
                    "reminder": call.get("reminder"),
                    "structured": call.get("structured"),
                    "correctionRequired": bool(call.get("correction")),
                    "rejectedRequests": call.get("rejected_requests") or None,
                    "thinkingDurationMs": item.thinking_duration_ms,
                    "params": message.request_params,
                },
            },
        )
    for tool in result.tool_calls:
        set_summary(
            tools, tool["tool_index"], public_tool_summary(tool["result_summary"])
        )
        await tool_call_mapper.upsert(db, {**tool, "run_id": message.run_id})
    if not models:
        message.details = result.metadata.snapshot()
        return
    if result.model_calls:
        for key in models[0]["usage"]:
            setattr(message, key, totals([m["usage"][key] for m in models]))
        # 历史金额来自 JSON 展示摘要的十进制字符串，不经浮点转换。
        for field, attr in (
            ("actualCost", "actual_cost"),
            ("estimatedCost", "estimated_cost"),
        ):
            amounts = [m["cost"][field] for m in models]
            setattr(
                message, attr, None if None in amounts else sum(map(Decimal, amounts))
            )
        last_output = result.model_calls[-1]["result"]
        message.currency = last_output.currency
        message.pricing_snapshot = (
            last_output.pricing_snapshot if len(models) == 1 else None
        )
    last = models[-1]["usage"]
    message.details = {
        **result.metadata.snapshot(),
        "modelCalls": models,
        "tools": tools,
        "contextUsage": last,
        "usage": {
            "total_tokens": totals([message.input_tokens, message.output_tokens])
        },
    }


async def create_turn(
    db, conversation, run, text: str, config: ModelConfig, rows, system_prompt: str
) -> Execution:
    system = await messages.add(
        db, conversation, run, MessageRole.SYSTEM, system_prompt
    )
    user = await messages.add(db, conversation, run, MessageRole.USER, text)
    answer = await messages.add(
        db,
        conversation,
        run,
        MessageRole.ASSISTANT,
        "",
        model=config.model,
        provider=config.provider,
        request_params={
            "maxTokens": config.output,
            "provider": config.provider,
            "modelCode": config.code,
            "modelName": config.name,
            "attemptNo": 1,
        },
        input_message_ids=[str(system.id), *(str(r.id) for r in rows), str(user.id)],
    )
    return Execution(
        run.request_id, run.conversation_id, run.id, user.id, answer.id, rows
    )


def snapshot(message, result: ProgressSnapshot, call_id: str):
    if message.call_id and message.call_id != call_id:
        raise ChatError("CALL_CONFLICT", "模型调用标识不一致")
    meta = result.metadata
    message.provider_request_id = meta.provider_request_id
    message.finish_reason = meta.finish_reason[:64] if meta.finish_reason else None
    message.thinking_duration_ms = result.thinking_duration_ms
    message.call_id = call_id


async def checkpoint(db, execution: Execution, result: ProgressSnapshot, call_id: str):
    message = await messages.assistant(db, execution.run, execution.assistant)
    if not message or message.id != execution.assistant or not call_id:
        raise ChatError("CALL_CONFLICT", "消息和模型调用标识不匹配")
    snapshot(message, result, call_id)
    await persist(db, message, result)
    message.status = MessageStatus.STREAMING


async def complete(
    db,
    run_id,
    status: MessageStatus,
    finished_at,
    result=None,
    call_id=None,
    message_id=None,
):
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
        await close_pending(db, run_id, status.value)
        await messages.interrupt(db, message, status)
        detail = message.details or {}
        for key in ("tools", "modelCalls"):
            for item in detail.get(key, []):
                if item["status"] == "RUNNING":
                    item["status"] = status.value
        if detail:
            from sqlalchemy.orm.attributes import flag_modified

            flag_modified(message, "details")

    message.status = status
    message.completed_at = finished_at
    return message.id


STATES = {"COMPLETED": "complete", "FAILED": "failed", "CANCELLED": "cancelled"}
ERRORS = {"FAILED": "回答失败", "CANCELLED": "生成已停止"}


def display_message(m: M, request_id: str) -> DisplayMessage:
    item = DisplayMessage(
        id=str(m.id),
        requestId=request_id if m.status in ("PENDING", "STREAMING") else None,
        role=m.role,
        text=getattr(m, "display_text", m.content),
        references=(m.protocol or {}).get("references", []),
        name=(m.request_params or {}).get("modelName") or display_name(m.model),
        status=STATES.get(m.status, "pending"),
        error=ERRORS.get(m.status),
    )
    if m.role != MessageRole.ASSISTANT:
        return item

    # 只返回展示字段，保留历史快照，不向客户端透传 metadata 或请求参数。
    if m.started_at and m.completed_at:
        item.durationMs = max(
            0, round((m.completed_at - m.started_at).total_seconds() * 1000)
        )
    elif m.started_at and item.status == "pending":
        item.elapsedMs = max(0, round((now() - m.started_at).total_seconds() * 1000))
    item.tools = [
        public_tool_summary(summary) for summary in (m.details or {}).get("tools", [])
    ]
    item.modelCalls = (m.details or {}).get("modelCalls", [])
    item.provider = m.provider
    item.finishReason = m.finish_reason
    item.thinkingContent = getattr(m, "display_thinking", m.thinking_content)
    item.thinkingDurationMs = m.thinking_duration_ms
    total = ((m.details or {}).get("usage") or {}).get("total_tokens")
    if total is None and m.input_tokens is not None and m.output_tokens is not None:
        total = m.input_tokens + m.output_tokens
    item.usage = MessageUsage(
        inputTokens=m.input_tokens,
        outputTokens=m.output_tokens,
        totalTokens=total,
        cacheReadTokens=m.cache_read_tokens,
        cacheWriteTokens=m.cache_write_tokens,
        reasoningTokens=m.reasoning_tokens,
    )
    item.cost = MessageCost(
        estimatedCost=m.estimated_cost,
        actualCost=m.actual_cost,
        currency=m.currency,
        pricingSnapshot=m.pricing_snapshot,
    )
    return item


def terminal_detail(message: M) -> dict:
    item = display_message(message, "")
    return dict(
        assistantMessageId=item.id,
        modelName=item.name,
        **item.model_dump(
            mode="json",
            include={
                "tools",
                "modelCalls",
                "usage",
                "cost",
                "provider",
                "finishReason",
                "durationMs",
                "thinkingDurationMs",
            },
        ),
    )


async def page(db, cid, before):
    rows = await messages.page(db, cid, before)
    PAGE_SIZE = messages.PAGE_SIZE
    return MessagePage(
        before=str(rows[PAGE_SIZE - 1][0].id) if len(rows) > PAGE_SIZE else None,
        items=[display_message(m, rid) for m, rid in reversed(rows[:PAGE_SIZE])],
    )
