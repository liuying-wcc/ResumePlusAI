"""模型可见的业务字段。读取和写入共用业务语义，操作规则在操作模型中定义。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Basic(Input):
    position: str | None = Field(None, description="期望应聘的职位名称")
    city: str | None = Field(None, description="期望工作的城市")
    salary: str | None = Field(None, description="期望薪资文本，如 15k-25k 或面议")
    status: str | None = Field(None, description="用户当前的求职状态")


class Period(Input):
    startDate: str | None = Field(None, description="经历开始年月，如 2024-01")
    endDate: str | None = Field(
        None, description="经历结束年月，如 2025-06，仍在持续时为“至今”"
    )


class Work(Period):
    company: str | None = Field(None, description="任职公司或组织名称")
    position: str | None = Field(None, description="用户在该单位实际担任的职位")
    description: str | None = Field(
        None, description="工作职责、主要工作及实际成果，支持 Markdown"
    )


class Education(Period):
    school: str | None = Field(None, description="就读院校名称")
    major: str | None = Field(None, description="所学专业名称")
    degree: str | None = Field(None, description="学历层次，如本科、硕士")
    studyType: str | None = Field(None, description="学习形式，如全日制、非全日制")


class Project(Input):
    name: str | None = Field(None, description="项目名称")
    role: str | None = Field(None, description="用户在项目中承担的角色")
    description: str | None = Field(
        None, description="项目背景、个人职责及主要工作，支持 Markdown"
    )
    highlights: list[str] | None = Field(
        None, description="项目亮点或实际成果，每项一条纯文本"
    )


class Body(Input):
    content: str | None = Field(None, description="正文，支持 Markdown")


class Skill(Body):
    content: str | None = Field(
        None, description="掌握的专业技能及熟练程度，支持 Markdown"
    )


class Honors(Body):
    content: str | None = Field(None, description="获得的荣誉及奖项，支持 Markdown")


class Custom(Body):
    content: str | None = Field(None, description="自定义模块正文，支持 Markdown")
    title: str | None = Field(None, description="自定义模块的展示标题，设置时不可为空")


MODELS = {
    "BASIC": Basic,
    "WORK": Work,
    "EDU": Education,
    "PROJECT": Project,
    "SKILL": Skill,
    "CUSTOM": Custom,
    "HONORS": Honors,
}
LABELS = {
    "BASIC": "求职意向",
    "EDU": "教育经历",
    "WORK": "工作经历",
    "PROJECT": "项目经历",
    "SKILL": "专业技能",
    "HONORS": "荣誉奖项",
    "CUSTOM": "自定义模块",
}
LISTS = {"WORK", "EDU", "PROJECT", "SKILL"}
Kind = Literal["BASIC", "WORK", "EDU", "PROJECT", "SKILL", "CUSTOM", "HONORS"]


KIND_DESCRIPTION = "简历模块类型，" + "，".join(
    f"{key} 为{label}" for key, label in LABELS.items()
)


class ReadResumeSectionArgs(Input):
    sectionType: Kind | None = Field(None, description=KIND_DESCRIPTION)
    target: str | None = Field(
        None,
        description="本轮模块或条目的完整 ref。也可单独传入本轮建议标识读取待采纳建议",
    )
    itemIndex: int | None = Field(
        None, ge=1, description="模块内条目的当前展示序号，从 1 开始"
    )
    sectionTitle: str | None = Field(
        None, description="自定义模块完整标题，精确匹配，仅适用于 CUSTOM"
    )

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.sectionTitle is not None:
            self.sectionTitle = self.sectionTitle.strip()
            if not self.sectionTitle or self.sectionType not in (None, "CUSTOM"):
                raise ValueError("标题仅用于自定义模块")
            self.sectionType = "CUSTOM"
            self.model_fields_set.add("sectionType")
        if not (self.target or self.sectionType):
            raise ValueError("指定类型或标识")
        if (self.target or "").startswith("suggestion_") and (
            self.sectionType or self.itemIndex
        ):
            raise ValueError("建议标识只能单独使用")
        return self
