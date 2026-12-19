import json
from typing import Literal

Event = Literal["resume_version","tool_start","tool_end","tool_error","tool_cancelled","start", "ready", "thinking_start", "thinking_delta", "thinking_end", "text", "error", "done"]
HEARTBEAT = ": keepalive\n\n"


def event(name: Event, **payload) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
