"""仅包含可回填给模型的字段，正文采用 Markdown。"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .schemas import Basic, Custom, Education, Honors, Input, Project, Skill, Work


class Entry(Input):
    ref: str = Field(description="本轮条目标识，用于修改、删除或排列条目")
    itemIndex: int = Field(ge=1, description="条目在当前模块中的展示序号，从 1 开始")
    text: str | None = Field(None, description="旧版条目附带的补充说明")


class WorkEntry(Work, Entry):
    current: bool | None = Field(None, description="是否仍在该单位任职")


class EducationEntry(Education, Entry):
    pass


class ProjectEntry(Project, Entry):
    pass


class SkillEntry(Skill, Entry):
    level: str | int | None = Field(None, description="该技能的熟练程度")


class Section(Input):
    ref: str = Field(description="本轮模块标识，用于模块级操作")


class BasicSection(Basic, Section):
    type: Literal["BASIC"] = Field(description="求职意向模块")


class WorkSection(Section):
    type: Literal["WORK"] = Field(description="工作经历模块")
    items: list[WorkEntry] = Field(description="本次读取的工作经历，按展示顺序排列")


class EducationSection(Section):
    type: Literal["EDU"] = Field(description="教育经历模块")
    items: list[EducationEntry] = Field(
        description="本次读取的教育经历，按展示顺序排列"
    )


class ProjectSection(Section):
    type: Literal["PROJECT"] = Field(description="项目经历模块")
    items: list[ProjectEntry] = Field(description="本次读取的项目经历，按展示顺序排列")


class SkillSection(Section):
    type: Literal["SKILL"] = Field(description="专业技能模块")
    items: list[SkillEntry] = Field(description="本次读取的技能条目，按展示顺序排列")


class HonorsSection(Honors, Section):
    type: Literal["HONORS"] = Field(description="荣誉奖项模块")


class CustomSection(Custom, Section):
    type: Literal["CUSTOM"] = Field(description="自定义模块")


ResumeSection = Annotated[
    BasicSection
    | WorkSection
    | EducationSection
    | ProjectSection
    | SkillSection
    | HonorsSection
    | CustomSection,
    Field(discriminator="type"),
]


class ReadResumeResult(Input):
    suggestion: dict | None = Field(
        None, description="只供参考的未采纳建议，不可将其中序号作为修改目标"
    )
    sections: list[ResumeSection] = Field(
        description="本次读取的可见简历模块，按展示顺序排列"
    )


class EditResumeResult(Input):
    success: Literal[True] = Field(True, description="修改请求已成功处理")
    suggestionCount: int = Field(
        ge=0,
        description="本轮按模块汇总后的待采纳建议条数（同一模块内的多项修改合并为 1 条模块建议）",
    )
    changeCount: int | None = Field(
        None, ge=1, description="本次调用已生效的修改操作项数"
    )
    applied: Literal[False] = Field(False, description="修改尚未应用到当前简历")
    unchanged: bool = Field(description="修改后的内容是否与原始内容相同")
    summary: str | None = Field(None, description="本轮累计修改涉及的操作和简历模块")

    @model_validator(mode="after")
    def check_state(self) -> Self:
        if bool(self.suggestionCount) == self.unchanged:
            raise ValueError("已生成建议与内容无变化必须二选一")
        return self
