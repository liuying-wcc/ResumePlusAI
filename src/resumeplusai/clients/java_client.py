import httpx

from ..core.config import settings


def create_client():
    return httpx.AsyncClient(
        base_url=settings.java_base_url,
        headers={"X-AI-Service-Token": settings.internal_service_token.get_secret_value()},
        timeout=httpx.Timeout(settings.java_read_timeout, connect=settings.java_connect_timeout),
        trust_env=False,
    )


async def request(client, method, path, **kwargs):
    response = await client.request(method, "/internal/ai/" + path, **kwargs)
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict) or result.get("code") != 200:
        raise ValueError("内部服务返回结果无法确认")
    return result["data"]
