"""进程内复用连接。写入请求由业务层按幂等语义决定是否重试。"""

from contextlib import asynccontextmanager

import httpx

from ..core.contracts import ChatError
from ..core.settings import settings


class JavaClient:
    def __init__(self):
        self._client = None

    def _create(self):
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

    @asynccontextmanager
    async def lifespan(self):
        async with self._create() as client:
            self._client = client
            try:
                yield
            finally:
                self._client = None

    @asynccontextmanager
    async def connection(self):
        if self._client is not None:
            yield self._client
        else:
            async with self._create() as client:
                yield client


java = JavaClient()


class JavaRejected(ChatError):
    def __init__(self, status, reason):
        self.status = status
        self.reason = reason
        code = {403: "FORBIDDEN", 404: "NOT_FOUND"}.get(status, "TOOL_FAILED")
        super().__init__(code, "业务服务拒绝请求，请刷新后重试")


async def request(client, method, path, **kwargs):
    try:
        response = await client.request(method, "/internal/ai/" + path, **kwargs)
        result = response.json()
        if not isinstance(result, dict):
            raise ChatError("TOOL_FAILED", "业务服务返回结果无法确认")
        if not response.is_success or result.get("code") != 200:
            raise JavaRejected(
                result.get("code") if response.is_success else response.status_code,
                result.get("message"),
            )
        return result["data"]
    except httpx.TimeoutException:
        raise TimeoutError from None
    except (httpx.HTTPError, KeyError, ValueError):
        raise ChatError("TOOL_FAILED", "业务服务返回结果无法确认") from None
