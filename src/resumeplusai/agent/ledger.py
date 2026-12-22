"""回合计时与串行保存。等待写入锁后才复制当前账本。"""

import asyncio
from copy import copy, deepcopy
from time import monotonic


class ThinkingClock:
    def __init__(self, result):
        self.result = result
        self.start = None

    def append(self, delta):
        if self.start is None:
            self.start = monotonic() - (self.result.thinking_duration_ms or 0) / 1000
        self.result.thinking_content = (self.result.thinking_content or "") + delta
        self.tick()

    def tick(self):
        if self.start is not None:
            self.result.thinking_duration_ms = round((monotonic() - self.start) * 1000)

    def finish(self):
        self.tick()
        self.start = None


class Checkpoints:
    """A failed write blocks all subsequent side effects for this turn."""

    def __init__(self, result, save):
        self.result = result
        self.save = save
        self.lock = asyncio.Lock()
        self.failed = None

    async def __call__(self):
        async with self.lock:
            if self.failed:
                raise self.failed
            try:
                snapshot = copy(self.result)
                snapshot.original_document = snapshot.candidate = None
                await self.save(deepcopy(snapshot))
            except Exception as exc:
                self.failed = exc
                raise
