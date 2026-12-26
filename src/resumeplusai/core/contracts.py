from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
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
    conversation: int | None
    run: int
    user_message: int
    assistant: int
    history: list
    history_tokens: int = 0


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
