import asyncio
from dataclasses import dataclass, field

import httpx

from ...core.settings import settings
from .results import RejectedResult, ToolError

MAX_PARALLEL = 3
TOOL_TIMEOUT = 10


def create_client():
    return httpx.AsyncClient(
        base_url=settings.java_base_url,
        headers={
            "X-AI-Service-Token": settings.internal_service_token.get_secret_value()
        },
        timeout=httpx.Timeout(
            settings.java_read_timeout, connect=settings.java_connect_timeout
        ),
        trust_env=False,
    )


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


@dataclass
class ToolState:
    """每个用户回合独立持有，不能注册到全局工具定义中。"""

    req: object
    result: object
    publish: object
    cache: dict = field(default_factory=dict)
    snapshot: object | None = None
    snapshot_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    recovering: bool = False


@dataclass(frozen=True)
class ToolContext:
    state: ToolState
    client: httpx.AsyncClient
    tasks: dict
    limit: asyncio.Semaphore

    @property
    def request(self):
        return self.state.req
