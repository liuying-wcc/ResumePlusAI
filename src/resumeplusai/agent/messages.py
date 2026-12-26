"""历史与本轮均保留工具交互，按请求顺序配对。"""

import json
from dataclasses import dataclass, field
from typing import ClassVar

from ..core.contracts import ChatError
from .tools.contracts import ToolOutcome, ToolRequest


@dataclass(frozen=True)
class SystemMessage:
    content: str
    role: ClassVar[str] = "system"


@dataclass(frozen=True)
class UserMessage:
    content: str
    role: ClassVar[str] = "user"


@dataclass(frozen=True)
class AssistantMessage:
    content: str
    tool_calls: tuple[ToolRequest, ...] = ()
    reasoning_content: str | None = None
    role: ClassVar[str] = "assistant"


@dataclass(frozen=True)
class ToolMessage:
    tool_call_id: str
    content: str
    role: ClassVar[str] = "tool"


type Message = SystemMessage | UserMessage | AssistantMessage | ToolMessage


def serialize(message: Message) -> dict:
    item = {"role": message.role, "content": message.content}
    if isinstance(message, ToolMessage):
        item["tool_call_id"] = message.tool_call_id
    if isinstance(message, AssistantMessage) and message.tool_calls:
        item["content"] = message.content or None
        item["tool_calls"] = [
            {
                "id": request.id,
                "type": "function",
                "function": {
                    "name": request.name,
                    "arguments": json.dumps(request.args, ensure_ascii=False),
                },
            }
            for request in message.tool_calls
        ]
        if message.reasoning_content:
            item["reasoning_content"] = message.reasoning_content
    return item


@dataclass
class MessageHistory:
    system: SystemMessage
    history: tuple[Message, ...]
    user: UserMessage
    _turn: list[Message] = field(default_factory=list, init=False)

    def append_exchange(self, assistant: AssistantMessage, outcomes: list[ToolOutcome]):
        ids = [r.id for r in assistant.tool_calls]
        results = {o.tool_call_id: o.content for o in outcomes}
        if (
            not ids
            or len(ids) != len(outcomes)
            or len(set(ids)) != len(ids)
            or set(ids) != results.keys()
        ):
            raise ChatError("TOOL_ARGUMENT", "工具调用与返回结果无法一一对应")
        self._turn.append(assistant)
        self._turn.extend(ToolMessage(uid, results[uid]) for uid in ids)

    def append_answer(self, text: str):
        self._turn.append(AssistantMessage(text))

    def append_correction(self, feedback: str):
        self._turn.append(UserMessage(feedback))

    def baseline(self):
        return [serialize(m) for m in (self.system, *self.history)]

    def render(self, reminder: str = "") -> list[dict]:
        system = SystemMessage(self.system.content + reminder)
        return [serialize(m) for m in (system, *self.history, self.user, *self._turn)]
