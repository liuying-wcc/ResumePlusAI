from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class Owner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    userId: PositiveInt


class RunRequest(Owner):
    requestId: UUID
    clientMessageId: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    conversationId: PositiveInt | None = None
    modelCode: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,19}$")
    text: str = Field(min_length=1, max_length=1000000)


class ModuleReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: Literal["RESUME", "SUGGESTION"]
    id: str = Field(pattern=r"^[1-9][0-9]{0,18}$")


class ChatRequest(RunRequest):
    resumeId: PositiveInt
    references: list[ModuleReference] = Field(default_factory=list)


class Query(Owner):
    conversationIds: list[PositiveInt] = Field(default_factory=list)
    action: Literal["list", "detail", "messages", "rename", "touch", "delete"]
    resumeId: PositiveInt
    id: PositiveInt | None = None
    title: str | None = Field(None, max_length=80)
    modelCode: str | None = Field(None, pattern=r"^[A-Z][A-Z0-9_]{0,19}$")
    before: PositiveInt | None = None


class AttachQuery(BaseModel):
    userId: int
    resumeId: int
    conversationId: int
    offset: int = Field(default=0, ge=0)
    thinkingOffset: int = Field(default=0, ge=0)
