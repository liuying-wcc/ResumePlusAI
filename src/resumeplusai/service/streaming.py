import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from time import monotonic

from ..core.contracts import ChatError, Execution
from ..core.settings import settings
from ..llm.context import used_tokens
from ..schema.vo import EVENT_FIELDS, Event

HEARTBEAT = ": keepalive\n\n"


def event(name: Event, **payload) -> str:
    payload = {
        key: value for key, value in payload.items() if key in EVENT_FIELDS[name]
    }
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


_active: dict[tuple[int, str], "RunControl"] = {}
_workers: set[asyncio.Task] = set()


class RunControl:
    """只取消本地在途生成。数据库事务负责裁决最终状态。"""

    def __init__(self):
        self._key = None
        self._finalizing = False
        self.saved = asyncio.Event()
        self.task: asyncio.Task | None = None

    def start(self, coroutine: Coroutine) -> None:
        self.task = asyncio.create_task(coroutine)
        _workers.add(self.task)
        self.task.add_done_callback(_workers.discard)

    def register(self, uid: int, request_id: str) -> None:
        # 只有成功创建执行记录的任务可以注册。重放不能挤掉原任务。
        self._key = (uid, request_id)
        _active[self._key] = self

    def cancel(self) -> None:
        if (
            not self._finalizing
            and self.task
            and not self.task.done()
            and not self.task.cancelling()
        ):
            self.task.cancel()

    def begin_finalization(self):
        self._finalizing = True

    def release(self):
        if _active.get(self._key) is self:
            del _active[self._key]
        self.saved.set()


async def cancel_local(uid: int, request_id: str):
    control = _active.get((uid, request_id))
    if control:
        control.cancel()
        # 不持有数据库锁等待。让原任务提交尚未达到定时保存间隔的最后一段文字。
        await control.saved.wait()


async def shutdown():
    tasks = list(_workers)
    for control in list(_active.values()):
        control.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


"""Single-worker broadcast log. Each subscriber owns its cursor, never the producer."""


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
            logging.getLogger(__name__).info(
                "AI disconnect grace expired request=%s",
                self.key[1] if self.key else None,
            )
            self._cancel()

    def attach(self, uid, request_id):
        self.key = (uid, request_id)
        running[self.key] = self

    def tool(self, kind, **data):
        self.publish(event(kind, **data))

    def end_thinking(self, mid, duration):
        if self.thinking_since is not None:
            self.durations[self.call_no] = duration
            self.thinking_since = None
            self.publish(
                event(
                    "thinking_end",
                    messageId=mid,
                    callNo=self.call_no,
                    thinkingDurationMs=duration,
                )
            )

    def publish(self, payload, delta=None, message_id=None, kind="text"):
        if delta and kind == "thinking_delta":
            if self.thinking_since is None:
                self.thinking_since = monotonic()
                self.publish(
                    event(
                        "thinking_start",
                        messageId=message_id,
                        callNo=self.call_no,
                        elapsedMs=0,
                    ),
                    message_id=message_id,
                )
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
                    await asyncio.wait_for(
                        self.changed.wait(), settings.sse_heartbeat_seconds
                    )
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
                    yield event(
                        kind,
                        messageId=mid,
                        callNo=call_no,
                        offset=start + skip,
                        delta=delta[skip:],
                    )
            elif payload is None:
                return
            elif offset is not None and payload.startswith("event: thinking_start"):
                if call_no in self.durations:
                    continue  # 已结束的思考只补发缺失内容与结束标记，不重新展开。
                elapsed = 0
                if self.thinking_since is not None:
                    elapsed = round((monotonic() - self.thinking_since) * 1000)
                yield event(
                    "thinking_start", messageId=mid, callNo=call_no, elapsedMs=elapsed
                )
            elif offset is None or payload.startswith(
                (
                    "event: resume_version",
                    "event: tool_",
                    "event: ready",
                    "event: done",
                    "event: error",
                    "event: thinking_end",
                )
            ):
                yield payload


log = logging.getLogger(__name__)


class StreamWriter:
    def __init__(self):
        self.control = RunControl()
        self.feed = Broadcast(self.control.cancel)

    async def _send(self, payload: str | None):
        self.feed.publish(payload)

    async def ready(self, execution: Execution):
        await self._send(
            event(
                "start",
                requestId=execution.request,
                conversationId=str(execution.conversation),
            )
        )
        await self._send(event("ready", userMessageId=str(execution.user_message)))

    async def replay(self, payload):
        await self._send(event("start", **payload))
        await self.error(ChatError("DUPLICATE", "消息已经提交，未重复调用"))

    async def error(self, error: ChatError, detail=None):
        await self._send(
            event("error", code=error.code, message=str(error), **(detail or {}))
        )

    async def done(self, detail: dict, context_limit: int):
        if detail.get("versionId"):
            await self._send(event("resume_version", versionId=detail["versionId"]))
        usage = detail.get("usage") or {}
        if detail.get("modelCalls"):
            u = detail["modelCalls"][-1]["usage"]
            usage = dict(
                inputTokens=u["input_tokens"],
                outputTokens=u["output_tokens"],
                reasoningTokens=u["reasoning_tokens"],
            )
        count = used_tokens(
            usage.get("inputTokens"),
            usage.get("outputTokens"),
            usage.get("reasoningTokens"),
        )
        await self._send(
            event(
                "done",
                **detail,
                contextTokens=count,
                estimated=False,
                contextLimit=context_limit,
            )
        )

    async def _produce(self, operation: Callable[[], Awaitable[None]]):
        try:
            await operation()
        except Exception as exc:
            log.error("stream finalization failed type=%s", type(exc).__name__)
            await self.error(ChatError("SAVE_FAILED", "无法确认回答已保存"))
        finally:
            self.control.release()
            await self._send(None)

    def stream(
        self, request, operation: Callable[[], Awaitable[None]]
    ) -> AsyncIterator[str]:
        # RunControl retains this task even if the response iterator closes.
        self.control.start(self._produce(operation))
        self.feed.wait_for_subscriber()
        return self.feed.subscribe()
