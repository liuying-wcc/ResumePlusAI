from pydantic import BaseModel


class ContextUsage(BaseModel):
    model: str
    tokens: int
    limit: int
    estimated: bool
    allowed: bool
