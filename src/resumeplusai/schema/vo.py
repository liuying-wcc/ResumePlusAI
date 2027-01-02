from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, computed_field, field_serializer


class MessageUsage(BaseModel):
    inputTokens: int | None
    outputTokens: int | None
    cacheReadTokens: int | None
    cacheWriteTokens: int | None
    reasoningTokens: int | None
    totalTokens: int | None


class MessageCost(BaseModel):
    estimatedCost: Decimal | None
    actualCost: Decimal | None
    currency: str | None
    pricingSnapshot: dict | None

    @field_serializer("estimatedCost", "actualCost", when_used="json")
    def decimal_string(self, amount: Decimal | None) -> str | None:
        return format(amount, "f") if amount is not None else None

    @computed_field
    @property
    def status(self) -> str:
        if self.actualCost is not None:
            return "CONFIRMED"
        if self.estimatedCost is not None:
            return "ESTIMATED"
        return "UNKNOWN"


class DisplayMessage(BaseModel):
    id: str
    requestId: str | None
    role: str
    text: str
    name: str | None
    status: str
    error: str | None
    references: list[str] = []
    tools: list[dict] = []
    modelCalls: list[dict] = []
    provider: str | None = None
    finishReason: str | None = None
    usage: MessageUsage | None = None
    cost: MessageCost | None = None
    elapsedMs: int | None = None
    durationMs: int | None = None
    thinkingContent: str | None = None
    thinkingDurationMs: int | None = None


class MessagePage(BaseModel):
    before: str | None
    items: list[DisplayMessage]


class ContextUsage(BaseModel):
    model: str
    tokens: int
    limit: int
    estimated: bool
    allowed: bool


class HealthVO(BaseModel):
    status: str
    service: str


class ModelVO(BaseModel):
    modelCode: str
    modelName: str
    contextLimit: int
    initialTokens: int
    defaultModel: bool


class ModelsVO(BaseModel):
    models: list[ModelVO]


class EnvStatusVO(BaseModel):
    providers: dict[str, bool]


class ModelTestVO(BaseModel):
    ok: bool
    latencyMs: int | None = None
    errorCode: str | None = None
    errorMessage: str | None = None


class StopVO(BaseModel):
    requestId: str
    status: str


class ConversationVO(BaseModel):
    id: str
    title: str
    modelCode: str | None
    running: bool
    requestId: str | None
    lastUsedAt: str


class ConversationListVO(BaseModel):
    busy: bool
    items: list[ConversationVO]


class DetailVO(BaseModel):
    usage: ContextUsage | None
    costSummary: dict


class IdVO(BaseModel):
    id: str


Event = Literal[
    "tool_start",
    "tool_end",
    "tool_error",
    "tool_cancelled",
    "start",
    "ready",
    "stage",
    "thinking_start",
    "thinking_delta",
    "thinking_end",
    "text",
    "result",
    "error",
    "done",
]

# StreamingResponse bypasses FastAPI's response_model filtering.
_delta = {"messageId", "callNo", "offset", "delta"}
_tool = {"callNo", "toolCallId", "title", "status", "order", "sections", "durationMs"}
_terminal = {
    "assistantMessageId",
    "modelName",
    "tools",
    "modelCalls",
    "usage",
    "cost",
    "provider",
    "finishReason",
    "durationMs",
    "thinkingDurationMs",
}
EVENT_FIELDS = {
    "start": {"requestId", "conversationId", "status", "assistantMessageId"},
    "ready": {"userMessageId"},
    "stage": {"stage", "label"},
    "thinking_start": {"messageId", "callNo", "elapsedMs"},
    "thinking_end": {"messageId", "callNo", "thinkingDurationMs"},
    "text": _delta,
    "thinking_delta": _delta,
    "result": {"requestId", "moduleType", "data", "rationale", "missingSkills", "empty"},
    "tool_start": _tool,
    "tool_end": _tool,
    "tool_error": _tool | {"reason"},
    "tool_cancelled": _tool,
    "done": _terminal | {"contextTokens", "contextLimit", "estimated"},
    "error": _terminal | {"code", "message"},
}


def public_tool_summary(summary: dict) -> dict:
    """历史和终态内的嵌套工具摘要沿用实时事件的公开字段。"""
    fields = (
        EVENT_FIELDS["tool_error"]
        if summary.get("status") in {"FAILED", "TIMED_OUT", "SKIPPED"}
        else _tool
    )
    return {key: value for key, value in summary.items() if key in fields}
