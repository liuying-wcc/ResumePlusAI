"""仅从服务端请求构造简历访问身份，模型只能提供补丁。"""

import asyncio
from dataclasses import dataclass
from uuid import UUID

from ...core.contracts import ChatError
from ...infrastructure.java_client import JavaRejected, java, request
from .responses import Binding, Quote, ReadResumeResponse, SubmitResumeResponse

TOOL_TIMEOUT = 10
CORRECTIONS = {
    "INVALID_ENTRY": "请核对目标模块、条目和字段类型。",
    "INVALID_SECTION": "检查模块类型、名称和排列，同类原生模块只保留一个。",
    "BUILTIN_SECTION_IMMUTABLE": "九大内置标准模块不可删除或重复新增；若不展示请清空其条目，仅 CUSTOM 允许增删整模块。",
    "MISSING_SECTION": "补丁遗漏了已有模块，请先读取完整简历后再提交。",
    "INVALID_URL": "公开链接必须为合法的 http 或 https 地址，且不得包含内嵌账号密码。",
    "PROTECTED_VALUE": "原字段含脱敏信息，保留原有脱敏标记及顺序，或改为编辑其他字段。",
    "INVALID_MARKUP": "请使用普通文本或 Markdown 标题、列表、强调和段落。",
}


async def _post(path: str, payload: dict):
    async with asyncio.timeout(TOOL_TIMEOUT), java.connection() as client:
        return await request(client, "POST", path, json=payload)


@dataclass(frozen=True, repr=False)
class ResumeClient:
    user_id: int
    resume_id: int
    request_id: UUID

    @classmethod
    def from_request(cls, req):
        return cls(req.userId, req.resumeId, req.requestId)

    def _query(self) -> dict:
        return {
            "userId": str(self.user_id),
            "resumeId": str(self.resume_id),
            "requestId": str(self.request_id),
        }

    async def bind(self, conversation_id, references):
        try:
            raw = await _post(
                "tools/bind-conversation",
                {
                    **self._query(),
                    "conversationId": str(conversation_id),
                    "references": [ref.model_dump() for ref in references],
                },
            )
        except JavaRejected as exc:
            if references and exc.status in (400, 404, 409, 422):
                raise ChatError(
                    "INVALID_REFERENCE", "引用已失效，请移除或重新选择"
                ) from None
            raise
        return Binding.model_validate(raw)

    async def suggestion(self, identifier: str) -> Quote:
        return Quote.model_validate(
            await _post("tools/read-resume?suggestionId=" + identifier, self._query())
        )

    async def read(self) -> ReadResumeResponse:
        raw = await _post("tools/read-resume", self._query())
        return ReadResumeResponse.model_validate(raw)

    async def submit(self, patch: dict) -> SubmitResumeResponse:
        try:
            raw = await _post(
                "tools/submit-resume-patch",
                {"query": self._query(), "patch": patch},
            )
        except JavaRejected as exc:
            if exc.status != 422 or exc.reason not in CORRECTIONS:
                raise
            raw = {"rejected": exc.reason}
        return SubmitResumeResponse.model_validate(raw)
