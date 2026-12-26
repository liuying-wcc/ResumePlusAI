"""单次用户请求的逻辑状态。连接、回调和业务依赖留在执行环境中。"""

from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

from ..core.contracts import ChatRunStatus, ModelMetadata, now
from ..llm.contracts import ModelOutput
from .messages import MessageHistory
from .tools.contracts import ToolCall, ToolRequest


@dataclass
class ModelCall:
    call_id: str
    call_no: int
    final_only: bool
    refs: list[str]
    in_context: bool = False
    reminder: str = ""
    correction: str = ""
    structured: bool = False
    output: ModelOutput = field(default_factory=ModelOutput)
    requests: list[ToolRequest] = field(default_factory=list)
    rejected_requests: list[ToolRequest] = field(default_factory=list)
    started_at: datetime = field(default_factory=now)
    finished_at: datetime | None = None
    status: str = "RUNNING"
    error_code: str | None = None

    def to_record(self) -> dict:
        return {
            "call_id": self.call_id,
            "call_no": self.call_no,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "error_code": self.error_code,
            "result": self.output,
            "requests": [r.to_record() for r in self.requests],
            "rejected_requests": [r.to_record() for r in self.rejected_requests],
            "refs": self.refs,
            "final_only": self.final_only,
            "reminder": self.reminder,
            "correction": self.correction,
            "structured": self.structured,
        }


@dataclass
class AgentState:
    run_id: int
    conversation_id: int | None
    messages: MessageHistory
    status: ChatRunStatus = ChatRunStatus.PREPARING
    model_calls: list[ModelCall] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)

    def start_call(self, initial_id: str, final_only: bool) -> ModelCall:
        refs = []
        for previous in self.model_calls:
            if previous.in_context:
                refs.extend([previous.call_id, *(r.id for r in previous.requests)])
        call = ModelCall(
            initial_id if not self.model_calls else str(uuid4()),
            len(self.model_calls) + 1,
            final_only,
            refs,
        )
        self.model_calls.append(call)
        return call

    @property
    def content(self) -> str:
        if self.model_calls and self.model_calls[-1].structured:
            return self.model_calls[-1].output.content
        return "".join(c.output.content for c in self.model_calls)

    @property
    def length(self) -> int:
        return sum(c.output.length for c in self.model_calls)

    @property
    def thinking_content(self) -> str | None:
        return (
            "".join(c.output.thinking_content or "" for c in self.model_calls) or None
        )

    @property
    def thinking_duration_ms(self) -> int | None:
        values = [c.output.thinking_duration_ms for c in self.model_calls]
        return (
            sum(n for n in values if n is not None)
            if any(n is not None for n in values)
            else None
        )

    @property
    def metadata(self) -> ModelMetadata:
        return (
            self.model_calls[-1].output.metadata
            if self.model_calls
            else ModelMetadata()
        )
