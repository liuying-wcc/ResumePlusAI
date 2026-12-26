import asyncio
import logging

from ..core.settings import settings
from ..service import run_service

log = logging.getLogger(__name__)


async def maintain(name, operation):
    while True:
        try:
            await operation()
        # 单次失败不应终止后续调度，日志仅记录错误类型。
        except Exception as exc:  # noqa: BLE001
            log.warning("maintenance failed job=%s type=%s", name, type(exc).__name__)
        await asyncio.sleep(30)


def start_maintenance_tasks() -> list[asyncio.Task]:
    if not settings.db_name:
        return []
    return [
        asyncio.create_task(maintain("expire", run_service.expire)),
    ]


async def stop_maintenance_tasks(tasks: list[asyncio.Task]):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
