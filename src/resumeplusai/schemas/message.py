from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, computed_field, field_serializer


@dataclass
class Execution:
    request: str
    conversation: int
    run: int
    user_message: int
    assistant: int
    history: list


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
