import json

from ..agent.prompts import SYSTEM_PROMPT
from ..core.contracts import (
    ChatError,
    Execution,
    MessageRole,
    MessageStatus,
    ModelConfig,
    ModelResult,
    now,
)
from ..llm.catalog import display_name
from ..mapper import message_mapper as messages
from ..mapper import model_call_mapper, tool_call_mapper
from ..schema.model import AiMessage as M
from ..schema.vo import DisplayMessage, MessageCost, MessagePage, MessageUsage


async def close_pending(db, run_id, state):
    await model_call_mapper.close_pending(db, run_id, state)
    await tool_call_mapper.close_pending(db, run_id, state)


"""与消息检查点使用同一个已锁定执行的事务。"""


def packed(value):
    return (
        json.dumps(value, ensure_ascii=False, default=str)
        if value is not None
        else None
    )


def usage_of(result):
    usage = result.metadata.usage
    inputs = usage.input_token_details or {} if usage else {}
    outputs = usage.output_token_details or {} if usage else {}
    return dict(
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        cache_read_tokens=inputs.get("cache_read"),
        cache_write_tokens=inputs.get("cache_creation"),
        reasoning_tokens=outputs.get("reasoning"),
    )


def totals(values):
    return None if None in values else sum(values)


async def persist(db, message, result):
    if not result.calls:
        return
    base = dict(chat_run_id=message.chat_run_id, assistant_message_id=message.id)
    models, tools, costs = [], [], []
    for call in result.calls:
        item = call["result"]
        usage = usage_of(item)
        costs.append(item)
        cost = MessageCost(
            estimatedCost=item.estimated_cost,
            actualCost=item.actual_cost,
            currency=item.currency,
            pricingSnapshot=item.pricing_snapshot,
        )
        models.append(
            dict(
                callNo=call["call_no"],
                textLength=item.length,
                thinkingLength=len(item.thinking_content or ""),
                thinkingDurationMs=item.thinking_duration_ms,
                status=call["status"],
                usage=usage,
                cost=cost.model_dump(mode="json"),
            )
        )
        await model_call_mapper.upsert(
            db,
            dict(
                **base,
                **usage,
                **{
                    k: v
                    for k, v in call.items()
                    if k not in ("result", "refs", "requests", "final_only")
                },
                provider=message.provider,
                model=message.model,
                model_code=message.request_params["modelCode"],
                provider_request_id=item.metadata.provider_request_id,
                finish_reason=item.metadata.finish_reason,
                estimated_cost=item.estimated_cost,
                actual_cost=item.actual_cost,
                currency=item.currency,
                pricing_snapshot=packed(item.pricing_snapshot),
                detail=packed(
                    dict(
                        finalOnly=call.get("final_only", False),
                        thinkingContent=item.thinking_content,
                        thinkingDurationMs=item.thinking_duration_ms,
                        inputs=[*message.input_message_ids, *call["refs"]],
                        requests=call["requests"],
                        metadata=item.metadata.snapshot(),
                        params=message.request_params,
                    )
                ),
            ),
        )
    for tool in result.tools:
        tools.append(dict(tool["result_summary"]))
        await tool_call_mapper.upsert(
            db,
            dict(
                **base,
                **{
                    k: packed(v)
                    if k in ("arguments", "result", "result_summary")
                    else v
                    for k, v in tool.items()
                },
            ),
        )
    if len(models) > 1:
        for key in models[0]["usage"]:
            setattr(message, key, totals([m["usage"][key] for m in models]))
        message.actual_cost = totals([c.actual_cost for c in costs])
        message.estimated_cost = totals([c.estimated_cost for c in costs])
        message.pricing_snapshot = None
    last = models[-1]["usage"]
    message.details = {
        **message.details,
        "modelCalls": models,
        "tools": tools,
        "contextUsage": last,
        "usage": {
            "total_tokens": totals([message.input_tokens, message.output_tokens])
        },
    }


async def create_turn(
    db, conversation, run, text: str, config: ModelConfig, rows
) -> Execution:
    system = await messages.add(
        db, conversation, run, MessageRole.SYSTEM, SYSTEM_PROMPT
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
    message.thinking_duration_ms = (
        result.thinking_duration_ms if message.thinking_content else None
    )
    message.call_id = call_id


async def checkpoint(db, execution: Execution, result: ModelResult, call_id: str):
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
        text=m.content,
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
    item.tools = (m.details or {}).get("tools", [])
    item.modelCalls = (m.details or {}).get("modelCalls", [])
    item.provider = m.provider
    item.finishReason = m.finish_reason
    item.thinkingContent = m.thinking_content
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
        before=str(rows[PAGE_SIZE - 1][0].seq_no) if len(rows) > PAGE_SIZE else None,
        items=[display_message(m, rid) for m, rid in reversed(rows[:PAGE_SIZE])],
    )
