from ..database.base import now
from ..core.enums import MessageRole
from ..pricing.catalog import display_name
from ..models.ai_message import AiMessage as M
from ..schemas.history import DisplayMessage
from ..schemas.message import MessageCost, MessageUsage

STATES = {"COMPLETED": "complete", "FAILED": "failed", "CANCELLED": "cancelled"}
ERRORS = {"FAILED": "回答失败", "CANCELLED": "生成已停止"}


def display_message(m: M, request_id: str) -> DisplayMessage:
    item = DisplayMessage(
        id=str(m.id), requestId=request_id if m.status in ("PENDING", "STREAMING") else None,
        role=m.role, text=m.content, name=(m.request_params or {}).get("modelName") or display_name(m.model),
        status=STATES.get(m.status, "pending"), error=ERRORS.get(m.status),
    )
    if m.role != MessageRole.ASSISTANT:
        return item

    # 只返回展示字段，保留历史快照，不向客户端透传 metadata 或请求参数。
    if m.started_at and m.completed_at:
        item.durationMs = max(0, round((m.completed_at - m.started_at).total_seconds() * 1000))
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
        inputTokens=m.input_tokens, outputTokens=m.output_tokens, totalTokens=total,
        cacheReadTokens=m.cache_read_tokens, cacheWriteTokens=m.cache_write_tokens,
        reasoningTokens=m.reasoning_tokens,
    )
    item.cost = MessageCost(
        estimatedCost=m.estimated_cost, actualCost=m.actual_cost,
        currency=m.currency, pricingSnapshot=m.pricing_snapshot,
    )
    return item


def terminal_detail(message: M) -> dict:
    item = display_message(message, "")
    return dict(assistantMessageId=item.id, modelName=item.name, **item.model_dump(
        mode="json", include={"tools", "modelCalls", "usage", "cost", "provider", "finishReason", "durationMs", "thinkingDurationMs"}
    ))
