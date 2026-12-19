"""Single-worker broadcast log. Each subscriber owns its cursor, never the producer."""
import asyncio
import logging
from time import monotonic
from collections.abc import Callable
from ..core.config import settings
from .events import HEARTBEAT, event

running = {}


class Broadcast:
    def __init__(self, cancel: Callable[[], None]):
        self._cancel = cancel
        self._subscribers = 0
        self._closed = False
        self._timer: asyncio.TimerHandle | None = None
        self.items = []
        self.changed = asyncio.Event()
        self.length = 0
        self.thinking_length = 0
        self.thinking_since = None
        self.call_no = 1
        self.durations = {}
        self.key = None

    def _disarm(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def wait_for_subscriber(self):
        # Also covers disconnects before the first response byte is sent.
        if not self._closed and not self._subscribers and self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(
                settings.chat_disconnect_grace_seconds, self._cancel_if_idle
            )

    def _cancel_if_idle(self):
        self._timer = None
        if not self._closed and not self._subscribers:
            logging.getLogger(__name__).info("AI disconnect grace expired request=%s",
                                             self.key[1] if self.key else None)
            self._cancel()

    def attach(self, uid, request_id):
        self.key = (uid, request_id)
        running[self.key] = self

    def end_thinking(self, mid, duration):
        if self.thinking_since is not None:
            self.durations[self.call_no] = duration
            self.thinking_since = None
            self.publish(event("thinking_end", messageId=mid, callNo=self.call_no, thinkingDurationMs=duration))

    def publish(self, payload, delta=None, message_id=None, kind="text"):
        if delta and kind == "thinking_delta":
            if self.thinking_since is None:
                self.thinking_since = monotonic()
                self.publish(event("thinking_start", messageId=message_id, callNo=self.call_no, elapsedMs=0), message_id=message_id)
            self.thinking_length += len(delta)
        elif delta:
            self.length += len(delta)
        self.items.append((payload, delta, message_id, kind, self.call_no))
        self.changed.set()
        self.changed = asyncio.Event()
        if payload is None and delta is None:
            self._closed = True
            self._disarm()
            if running.get(self.key) is self:
                del running[self.key]

    async def subscribe(self, offset=None, thinking_offset=0):
        self._subscribers += 1
        self._disarm()
        try:
            async for chunk in self._read(offset, thinking_offset):
                yield chunk
        finally:
            self._subscribers -= 1
            self.wait_for_subscriber()

    async def _read(self, offset, thinking_offset):
        # Replay ready so a reconnected client can leave recovery even before the first delta.
        index = 0
        positions = {"text": 0, "thinking_delta": 0}
        offsets = {"text": offset or 0, "thinking_delta": thinking_offset}
        while True:
            if index == len(self.items):
                try:
                    await asyncio.wait_for(self.changed.wait(), settings.sse_heartbeat_seconds)
                except TimeoutError:
                    yield HEARTBEAT
                continue
            payload, delta, mid, kind, call_no = self.items[index]
            index += 1
            if delta is not None:
                start = positions[kind]
                positions[kind] += len(delta)
                skip = max(0, offsets[kind] - start)
                if skip < len(delta):
                    yield event(kind, messageId=mid, callNo=call_no, offset=start+skip, delta=delta[skip:])
            elif payload is None:
                return
            elif offset is not None and payload.startswith("event: thinking_start"):
                if call_no in self.durations:
                    continue  # 已结束的思考只补发缺失内容与结束标记，不重新展开。
                elapsed = 0
                if self.thinking_since is not None:
                    elapsed = round((monotonic() - self.thinking_since) * 1000)
                yield event("thinking_start", messageId=mid, callNo=call_no, elapsedMs=elapsed)
            elif offset is None or payload.startswith(("event: resume_version", "event: tool_", "event: ready", "event: done", "event: error", "event: thinking_end")):
                yield payload
