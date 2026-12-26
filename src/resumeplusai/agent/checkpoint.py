"""单回合进度。调用记录按序追加，终态提交后不再修改。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..core.contracts import ModelMetadata

if TYPE_CHECKING:
    from .state import AgentState


@dataclass(frozen=True)
class ProgressSnapshot:
    """可落库的消息进度和调用增量。没有运行时依赖、业务工作副本或完整上下文。"""

    content: str
    thinking_content: str | None
    thinking_duration_ms: int | None
    metadata: ModelMetadata
    model_calls: tuple[dict, ...]
    tool_calls: tuple[dict, ...]


class ProgressCheckpointer:
    def __init__(
        self, state: "AgentState", save: Callable[[ProgressSnapshot], Awaitable[None]]
    ):
        self.state = state
        self.save = save
        self._lock = asyncio.Lock()
        self._failed: Exception | None = None
        self._finished_models = 0
        self._tool_status: dict[int, str] = {}

    @property
    def failed(self) -> bool:
        return self._failed is not None

    def snapshot(self) -> ProgressSnapshot:
        # 模型串行，同一时刻至多一个在途。工具并行，须分别确认每个工具的状态。
        state = self.state
        return ProgressSnapshot(
            content=state.content,
            thinking_content=state.thinking_content,
            thinking_duration_ms=state.thinking_duration_ms,
            metadata=state.metadata.model_copy(deep=True),
            model_calls=tuple(
                deepcopy(call.to_record())
                for call in state.model_calls[self._finished_models :]
            ),
            tool_calls=tuple(
                deepcopy(call.to_record())
                for index, call in enumerate(state.tool_calls, 1)
                if self._tool_status.get(index) != call.status
            ),
        )

    async def __call__(self, *, critical=True) -> bool:
        async with self._lock:
            if self._failed:
                raise self._failed
            try:
                # 获锁后再复制。只按已提交的快照推进游标，保存期间状态可能继续变化。
                progress = self.snapshot()
                await self.save(progress)
                for call in progress.model_calls:
                    if call["status"] != "RUNNING":
                        self._finished_models = call["call_no"]
                for call in progress.tool_calls:
                    self._tool_status[call["tool_index"]] = call["status"]
                return True
            except Exception as exc:
                if not critical:
                    logging.getLogger(__name__).warning(
                        "定时保存失败，等待补存 type=%s", type(exc).__name__
                    )
                    return False
                self._failed = exc
                raise
