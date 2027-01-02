"""路线 B 全 10 类模块回填给模型的读取结果与编辑回执，正文均转为 Markdown。"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .schemas import (
    Basic,
    Custom,
    Education,
    Honors,
    Input,
    Intern,
    Opensource,
    Project,
    Skill,
    Summary,
    Work,
)


class Entry(Input):
    ref: str = Field(description="本轮条目标识，用于修改、删除或排列条目")
    itemIndex: int = Field(ge=1, description="条目在当前模块中的展示序号，从 1 开始")


class SummaryEntry(Summary, Entry):
    pass


class EducationEntry(Education, Entry):
    pass


class WorkEntry(Work, Entry):
    pass


class InternEntry(Intern, Entry):
    pass


class ProjectEntry(Project, Entry):
    pass


class OpensourceEntry(Opensource, Entry):
    pass


class SkillEntry(Skill, Entry):
    pass


class HonorsEntry(Honors, Entry):
    pass


class Section(Input):
    ref: str = Field(description="本轮模块标识，用于模块级操作")


class BasicSection(Basic, Section):
    type: Literal["BASIC"] = Field(description="求职意向模块")


class SummarySection(Section):
    type: Literal["SUMMARY"] = Field(description="个人总结模块")
    items: list[SummaryEntry] = Field(description="个人总结条目列表")


class EducationSection(Section):
    type: Literal["EDU"] = Field(description="教育经历模块")
    items: list[EducationEntry] = Field(description="教育经历条目列表")


class WorkSection(Section):
    type: Literal["WORK"] = Field(description="工作经历模块")
    items: list[WorkEntry] = Field(description="工作经历条目列表")


class InternSection(Section):
    type: Literal["INTERN"] = Field(description="实习经历模块")
    items: list[InternEntry] = Field(description="实习经历条目列表")


class ProjectSection(Section):
    type: Literal["PROJECT"] = Field(description="项目经历模块")
    items: list[ProjectEntry] = Field(description="项目经历条目列表")


class OpensourceSection(Section):
    type: Literal["OPENSOURCE"] = Field(description="开源贡献模块")
    items: list[OpensourceEntry] = Field(description="开源贡献条目列表")


class SkillSection(Section):
    type: Literal["SKILL"] = Field(description="专业技能模块")
    items: list[SkillEntry] = Field(description="专业技能条目列表")


class HonorsSection(Section):
    type: Literal["HONORS"] = Field(description="荣誉与证书模块")
    items: list[HonorsEntry] = Field(description="荣誉与证书条目列表")


class CustomSection(Custom, Section):
    type: Literal["CUSTOM"] = Field(description="自定义模块")


ResumeSection = Annotated[
    BasicSection
    | SummarySection
    | EducationSection
    | WorkSection
    | InternSection
    | ProjectSection
    | OpensourceSection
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
