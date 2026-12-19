from uuid import UUID
from pydantic import BaseModel, Field, PositiveInt, ConfigDict


class Owner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    userId: PositiveInt


class ChatRequest(Owner):
    requestId: UUID
    clientMessageId: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    resumeId: PositiveInt
    versionId: PositiveInt | None = None
    baseHash: str = Field(pattern=r'^[0-9a-f]{64}$')
    conversationId: PositiveInt | None = None
    modelCode: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,19}$")
    text: str = Field(min_length=1, max_length=1000000)
