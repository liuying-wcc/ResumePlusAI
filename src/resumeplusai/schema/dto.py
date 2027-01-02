from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

RecommendModuleKind = Literal[
    "BASIC",
    "SUMMARY",
    "EDU",
    "WORK",
    "INTERN",
    "PROJECT",
    "OPENSOURCE",
    "SKILL",
    "HONORS",
]


class Owner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    userId: PositiveInt


class RunRequest(Owner):
    requestId: UUID
    clientMessageId: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    conversationId: PositiveInt | None = None
    modelCode: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    text: str = Field(min_length=1, max_length=1000000)


class ModuleReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: Literal["RESUME", "SUGGESTION"]
    id: str = Field(pattern=r"^[1-9][0-9]{0,18}$")


class JobContext(BaseModel):
    """Java 侧已剔除个人备注 notes 后的目标岗位脱敏上下文。"""

    model_config = ConfigDict(extra="forbid")
    jobId: PositiveInt
    company: str = ""
    title: str = ""
    department: str = ""
    city: str = ""
    salary: str = ""
    description: str = ""


class ChatRequest(RunRequest):
    resumeId: PositiveInt
    references: list[ModuleReference] = Field(default_factory=list)
    allowReadProfile: bool = False
    job: JobContext | None = None
    basicIntent: dict[str, str] = Field(default_factory=dict)


class ConfirmedModule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    moduleType: RecommendModuleKind
    data: dict[str, Any] = Field(default_factory=dict)


class RecommendStepRequest(Owner):
    """Java AiRecommendInternalDTO 对应的单步推荐请求（必须关联有效在用岗位）。"""

    requestId: UUID
    resumeId: PositiveInt
    modelCode: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    moduleType: RecommendModuleKind
    job: JobContext
    materials: list[dict[str, Any]] = Field(default_factory=list)
    confirmedModules: list[ConfirmedModule] = Field(default_factory=list, max_length=9)


class Query(Owner):
    conversationIds: list[PositiveInt] = Field(default_factory=list)
    action: Literal["list", "detail", "messages", "rename", "touch", "delete"]
    resumeId: PositiveInt
    id: PositiveInt | None = None
    title: str | None = Field(None, max_length=80)
    modelCode: str | None = Field(None, pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    before: PositiveInt | None = None


class AttachQuery(BaseModel):
    userId: int
    resumeId: int
    conversationId: int
    offset: int = Field(default=0, ge=0)
    thinkingOffset: int = Field(default=0, ge=0)


class ModelTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    providerCode: str = Field(min_length=1, max_length=64)
    builtinProvider: bool = False
    protocol: Literal["openai_chat"] = "openai_chat"
    baseUrl: str = Field(min_length=1, max_length=255)
    modelId: str = Field(min_length=1, max_length=128)
    apiKey: str | None = None
