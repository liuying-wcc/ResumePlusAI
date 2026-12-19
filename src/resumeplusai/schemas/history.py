from pydantic import BaseModel

from .message import MessageCost, MessageUsage


class DisplayMessage(BaseModel):
    id: str
    requestId: str | None
    role: str
    text: str
    name: str | None
    status: str
    error: str | None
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
