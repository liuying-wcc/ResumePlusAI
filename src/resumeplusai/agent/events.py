"""由应用层把模型和工具进度转换成具体的传输协议。"""

import logging
from typing import Protocol

from ..core.contracts import StreamDelta


class AgentEvents(Protocol):
    def begin_call(self, number: int) -> None: ...
    def delta(self, part: StreamDelta) -> None: ...
    def end_thinking(self, duration_ms: int | None) -> None: ...
    def tool(self, kind: str, **data) -> None: ...


class EventListeners:
    """进度通知不参与提交，单个观察者异常不得影响执行或其他观察者。"""

    def __init__(self, listeners):
        self.listeners = tuple(listeners)

    def emit(self, kind, *args, **data):
        for listener in self.listeners:
            try:
                callback = getattr(listener, kind, None)
                if callback:
                    callback(*args, **data)
            except Exception as exc:  # noqa: BLE001  隔离观察者
                logging.getLogger(__name__).warning(
                    "listener failed event=%s type=%s", kind, type(exc).__name__
                )

    def begin_call(self, number: int):
        self.emit("begin_call", number)

    def delta(self, part: StreamDelta):
        self.emit("delta", part)

    def end_thinking(self, duration_ms: int | None):
        self.emit("end_thinking", duration_ms)

    def tool(self, kind: str, **data):
        self.emit("tool", kind, **data)
