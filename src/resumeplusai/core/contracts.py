from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from io import StringIO
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatRunStatus(StrEnum):
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SUCCEEDED = "SUCCEEDED"


ACTIVE_RUNS = (ChatRunStatus.PREPARING, ChatRunStatus.RUNNING)


class MessageStatus(StrEnum):
    PENDING = "PENDING"
    STREAMING = "STREAMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ModelProvider(StrEnum):
    GLM = "GLM"
    QWEN = "QWEN"
    DEEPSEEK = "DEEPSEEK"


class ChatError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Execution:
    request: str
    conversation: int
    run: int
    user_message: int
    assistant: int
    history: list


@dataclass(frozen=True)
class ModelConfig:
    protocol: str
    provider: str
    code: str
    name: str
    model: str
    url: str
    limit: int
    output: int
    key: str = field(repr=False)
    timeout: int


class ModelUsage(BaseModel):
    # 保留供应商返回的缓存、推理等细分用量。未返回的计数不视为零。
    # 仅接收用量字段，避免第三方扩展夹带正文、请求头等无关数据。
    input_token_details: dict[str, int | None] | None = None
    output_token_details: dict[str, int | None] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ModelMetadata(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    provider_request_id: str | None = Field(default=None, alias="providerRequestId")
    response_id: str | None = Field(default=None, alias="responseId")
    finish_reason: str | None = Field(default=None, alias="finishReason")
    response_model: str | None = Field(default=None, alias="responseModel")
    raw_usage: dict[str, int] = Field(default_factory=dict, alias="rawUsage")
    usage: ModelUsage | None = None

    def update_usage(self, chunk: dict) -> None:
        # 分块可能仅提供部分统计。相同字段使用最新累计值，保留先前的细分项。
        snapshot = self.usage.model_dump(exclude_none=True) if self.usage else {}
        received = ModelUsage.model_validate(chunk).model_dump(exclude_none=True)
        for key, value in received.items():
            if isinstance(value, dict):
                snapshot.setdefault(key, {}).update(value)
            else:
                snapshot[key] = value
        self.usage = ModelUsage.model_validate(snapshot)

    def snapshot(self) -> dict:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


@dataclass
class ModelResult:
    candidate: dict | None = field(default=None, repr=False)
    original_document: dict | None = field(default=None, repr=False)
    calls: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    metadata: ModelMetadata = field(default_factory=ModelMetadata)
    # 由计价模块提供。None 表示未知，不能用零替代。
    estimated_cost: Decimal | None = None
    actual_cost: Decimal | None = None
    currency: str | None = None
    pricing_snapshot: dict | None = None
    # 只接收适配器明确标记为可展示的内容，不从原始响应推断。
    thinking_content: str | None = None
    thinking_duration_ms: int | None = None
    _text: StringIO = field(default_factory=StringIO, repr=False)

    def append(self, delta: str) -> None:
        self._text.write(delta)

    @property
    def content(self) -> str:
        return self._text.getvalue()

    @property
    def length(self) -> int:
        return self._text.tell()


@dataclass(frozen=True)
class StreamDelta:
    kind: Literal["thinking_delta", "text"]
    text: str


def now():
    return datetime.now(UTC).replace(tzinfo=None)


class RequestError(Exception):
    def __init__(self, status, detail=None):
        self.status = status
        self.detail = detail
