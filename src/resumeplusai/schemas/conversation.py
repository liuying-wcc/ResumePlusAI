from typing import Literal
from pydantic import PositiveInt, Field
from .chat import Owner


class Query(Owner):
    action: Literal["list","detail","messages","rename","touch","delete"]
    resumeId: PositiveInt
    id: PositiveInt | None = None
    title: str | None = Field(None, max_length=80)
    modelCode: str | None = Field(None, pattern=r"^[A-Z][A-Z0-9_]{0,19}$")
    before: PositiveInt | None = None
