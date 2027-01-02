"""只读访问 Java /internal/ai/tools/read-profile-items（严禁 info 与任何写操作）。"""

import asyncio
from dataclasses import dataclass
from uuid import UUID

from ...infrastructure.java_client import JavaRejected, java, request

PROFILE_TOOL_TIMEOUT = 10


class ProfileAccessDenied(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, repr=False)
class ProfileClient:
    user_id: int
    resume_id: int
    request_id: UUID

    @classmethod
    def from_request(cls, req) -> "ProfileClient":
        return cls(req.userId, req.resumeId, req.requestId)

    def _query(self) -> dict:
        return {
            "userId": str(self.user_id),
            "resumeId": str(self.resume_id),
            "requestId": str(self.request_id),
        }

    async def read_items(self, categories: list[str] | None = None) -> dict[str, list[dict]]:
        payload: dict = {"query": self._query()}
        if categories:
            payload["categories"] = categories
        try:
            async with asyncio.timeout(PROFILE_TOOL_TIMEOUT), java.connection() as client:
                raw = await request(client, "POST", "tools/read-profile-items", json=payload)
        except JavaRejected as exc:
            if exc.status == 403:
                raise ProfileAccessDenied(
                    "PROFILE_FORBIDDEN", "当前对话未授权读取基础简历素材库。"
                ) from None
            if exc.status == 400:
                raise ProfileAccessDenied(
                    "INVALID_CATEGORY", "素材分类参数无效，仅支持 8 类内容素材。"
                ) from None
            raise
        items = raw.get("items") if isinstance(raw, dict) else None
        return items if isinstance(items, dict) else {}
