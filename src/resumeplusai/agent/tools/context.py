import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar, cast

from .results import RejectedResult, ToolError

MAX_PARALLEL = 3
T = TypeVar("T")


@dataclass(frozen=True)
class Correction:
    """工具明确拒绝且未写入，反馈给模型继续决策。"""

    reason: str
    title: str
    feedback: RejectedResult

    @classmethod
    def for_error(cls, code, suggestion, **details):
        return cls(
            code,
            "调整工具请求",
            RejectedResult(
                error=ToolError(code=code, suggestion=suggestion, **details)
            ),
        )


@dataclass(frozen=True)
class ToolContext:
    """本轮由应用注入的业务依赖。模型参数无法提供或覆盖它们。"""

    dependencies: Mapping[type, object]
    limit: asyncio.Semaphore

    def require(self, service: type[T]) -> T:
        return cast(T, self.dependencies[service])
