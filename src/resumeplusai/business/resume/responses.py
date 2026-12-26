"""Java 接口响应。读取使用脱敏后的 sections。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import Kind


class Response(BaseModel):
    model_config = ConfigDict(strict=True)


class LegacySkill(Response):
    name: str | None = Field(None, description="旧版技能名称")
    level: str | int | None = Field(None, description="该技能的熟练程度")


class LegacySkillGroup(Response):
    category: str | None = Field(None, description="旧版技能分类")
    skills: list[LegacySkill] | None = Field(None, description="分类下的技能及熟练程度")


class SectionData(Response):
    intent: dict | None = Field(None, description="抬头中的求职意向")
    items: list[dict] = Field(default_factory=list, description="列表模块中的脱敏条目")
    title: str | None = Field(None, description="自定义模块标题")
    content: str | None = Field(None, description="自定义或荣誉模块的脱敏富文本")


class ResumeRow(Response):
    contentId: str = Field(
        min_length=1, description="Java 内容行标识，仅供内部合并修改"
    )
    type: Kind = Field(description="简历模块类型")
    data: SectionData = Field(description="模块的脱敏业务数据")


class ReadResumeResponse(Response):
    sections: list[ResumeRow] = Field(description="按展示顺序排列的可见模块")

    def rows(self) -> list[dict]:
        return [row.model_dump(exclude_unset=True) for row in self.sections]


class Quote(Response):
    source: Literal["RESUME", "SUGGESTION"]
    type: Kind | Literal["ORDER"]
    contentId: str
    data: SectionData
    operation: str | None = None
    note: str | None = None


class Available(Response):
    id: str = Field(pattern=r"^[1-9][0-9]{0,18}$")
    type: Kind | Literal["ORDER"]
    operation: str


class Binding(Response):
    references: list[Quote]
    available: list[Available]


class SubmitResumeResponse(Response):
    rejected: str | None = Field(None, description="Java 拒绝本次修改的业务错误码")
    unchanged: bool = Field(False, description="合并结果是否与原始内容相同")
    model_config = ConfigDict(strict=True, extra="forbid")
    suggestionCount: int = Field(0, ge=0, description="当前回合累计建议条数")
    sections: list[ResumeRow] | None = Field(None, description="工作副本的脱敏可见模块")

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if sum((bool(self.rejected), self.unchanged, bool(self.suggestionCount))) != 1:
            raise ValueError("修改结果缺失或冲突")
        if self.suggestionCount and self.sections is None:
            raise ValueError("工作副本缺少脱敏模块")
        return self

    def rows(self) -> list[dict]:
        if self.sections is None:
            raise ValueError("缺少脱敏模块")
        return [row.model_dump(exclude_unset=True) for row in self.sections]
