import asyncio
from collections.abc import Coroutine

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
        if not self._finalizing and self.task and not self.task.done() and not self.task.cancelling():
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
