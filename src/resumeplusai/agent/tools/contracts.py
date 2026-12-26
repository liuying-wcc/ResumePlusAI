"""模型发出的请求、执行器的调用记录和返回给模型的结果。"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import uuid4

from ...core.contracts import now


@dataclass(frozen=True)
class ToolRequest:
    id: str
    name: str
    args: dict
    index: int
    error: dict | None = None

    def to_record(self) -> dict:
        record = {
            "name": self.name,
            "args": self.args,
            "id": self.id,
            "type": "tool_call",
        }
        if self.error:
            record["error"] = self.error
        return record


@dataclass(frozen=True)
class ToolOutcome:
    # 供应商的调用 ID 只用于模型协议配对。内部记录和 SSE 使用 ToolCall.tool_call_id。
    tool_call_id: str
    status: Literal["SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT", "SKIPPED"]
    content: str = ""
    data: dict | None = None
    error_code: str | None = None
    summary: dict = field(default_factory=dict)


@dataclass
class ToolCall:
    request: ToolRequest
    model_call_id: str
    call_no: int
    tool_index: int
    title: str
    tool_call_id: str = field(default_factory=lambda: str(uuid4()))
    started_at: datetime = field(default_factory=now)
    finished_at: datetime | None = None
    duration_ms: int | None = None
    outcome: ToolOutcome | None = None

    @property
    def status(self) -> str:
        return self.outcome.status if self.outcome else "RUNNING"

    @property
    def error_code(self) -> str | None:
        return self.outcome.error_code if self.outcome else None

    @property
    def result_summary(self) -> dict:
        result = {
            "title": self.title,
            **(self.outcome.summary if self.outcome else {}),
            "callNo": self.call_no,
            "toolCallId": self.tool_call_id,
            "order": self.tool_index,
            "status": self.status,
        }
        if self.duration_ms is not None:
            result["durationMs"] = self.duration_ms
        return result

    def to_record(self) -> dict:
        return {
            "tool_call_id": self.tool_call_id,
            "provider_tool_call_id": self.request.id,
            "model_call_id": self.model_call_id,
            "tool_name": self.request.name,
            "tool_index": self.tool_index,
            "arguments": self.request.args,
            "result": self.outcome.data if self.outcome else None,
            "content": self.outcome.content if self.outcome else None,
            "result_summary": self.result_summary,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "error_code": self.error_code,
        }
