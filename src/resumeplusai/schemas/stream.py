from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class StreamDelta:
    kind: Literal["thinking_delta", "text"]
    text: str
