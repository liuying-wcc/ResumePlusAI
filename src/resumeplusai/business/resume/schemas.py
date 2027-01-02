"""路线 B 全 10 类简历模块的模型可见字段契约（9 大内置标准模块 + CUSTOM）。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Basic(Input):
    position: str | None = Field(None, description="期望应聘的职位名称")
    city: str | None = Field(None, description="期望工作的城市")
    salary: str | None = Field(None, description="期望薪资文本，如 25k-35k 或面议")
    status: str | None = Field(None, description="当前求职状态")


class RichBody(Input):
    content: str | None = Field(None, description="正文，支持 Markdown")


class Summary(RichBody):
    content: str | None = Field(None, description="个人总结正文，支持 Markdown")


class Honors(RichBody):
    content: str | None = Field(None, description="荣誉与证书正文，支持 Markdown")


class Skill(RichBody):
    name: str | None = Field(None, description="可选的技能分组辨认名")
    content: str | None = Field(None, description="专业技能正文，支持 Markdown")


class Education(Input):
    school: str | None = Field(None, description="就读院校名称")
    major: str | None = Field(None, description="所学专业名称")
    degree: str | None = Field(None, description="学历层次，如本科、硕士")
    studyType: str | None = Field(None, description="学习形式，如全日制、非全日制")
    startDate: str | None = Field(None, description="入学年月，格式 YYYY.MM")
    endDate: str | None = Field(None, description="毕业年月，格式 YYYY.MM")
    expectedGraduation: bool | None = Field(None, description="是否预计毕业")
    gpa: str | None = Field(None, description="GPA，如 3.8/4.0")
    rank: str | None = Field(None, description="专业排名，如前 5%")
    courses: str | None = Field(None, description="核心主修课程")


class Experience(Input):
    company: str | None = Field(None, description="公司或组织名称")
    role: str | None = Field(None, description="担任职位名称")
    department: str | None = Field(None, description="所在部门")
    startDate: str | None = Field(None, description="开始年月，格式 YYYY.MM")
    endDate: str | None = Field(None, description="结束年月，格式 YYYY.MM（在职可为空）")
    isCurrent: bool | None = Field(None, description="是否至今仍在职/在实习")
    techStack: list[str] | None = Field(None, description="核心技术栈标签列表")
    bullets: list[str] | None = Field(
        None,
        description="职责与成果要点列表，每条支持 Markdown；整组替换，追加时保留原项",
    )


class Work(Experience):
    pass


class Intern(Experience):
    pass


class Project(Input):
    name: str | None = Field(None, description="项目名称")
    role: str | None = Field(None, description="在项目中担任的角色")
    startDate: str | None = Field(None, description="开始年月，格式 YYYY.MM")
    endDate: str | None = Field(None, description="结束年月，格式 YYYY.MM（进行中可为空）")
    isCurrent: bool | None = Field(None, description="是否仍在进行中")
    link: str | None = Field(None, description="项目公开链接（合法 http/https URL）")
    techStack: list[str] | None = Field(None, description="项目技术栈标签列表")
    description: str | None = Field(None, description="项目背景与简介（纯文本）")
    highlights: list[str] | None = Field(
        None,
        description="项目亮点与成果列表，每条支持 Markdown；整组替换，追加时保留原项",
    )


class Opensource(Input):
    projectName: str | None = Field(None, description="开源项目名称")
    date: str | None = Field(None, description="贡献时间，格式 YYYY.MM")
    projectUrl: str | None = Field(None, description="项目主页或仓库公开链接（http/https）")
    contributionUrl: str | None = Field(
        None, description="PR / Commit / Issue 公开链接（http/https）"
    )
    description: str | None = Field(None, description="开源贡献说明，支持 Markdown")


class Custom(RichBody):
    title: str | None = Field(None, description="自定义模块展示标题，不可为空且不超过 50 字")
    content: str | None = Field(None, description="自定义模块正文，支持 Markdown")


MODELS = {
    "BASIC": Basic,
    "SUMMARY": Summary,
    "EDU": Education,
    "WORK": Work,
    "INTERN": Intern,
    "PROJECT": Project,
    "OPENSOURCE": Opensource,
    "SKILL": Skill,
    "HONORS": Honors,
    "CUSTOM": Custom,
}

LABELS = {
    "BASIC": "求职意向",
    "SUMMARY": "个人总结",
    "EDU": "教育经历",
    "WORK": "工作经历",
    "INTERN": "实习经历",
    "PROJECT": "项目经历",
    "OPENSOURCE": "开源贡献",
    "SKILL": "专业技能",
    "HONORS": "荣誉与证书",
    "CUSTOM": "自定义模块",
}

# 路线 B 下除 BASIC 与 CUSTOM 外，其余 8 大标准内容模块均为 items 列表结构。
LISTS = {
    "SUMMARY",
    "EDU",
    "WORK",
    "INTERN",
    "PROJECT",
    "OPENSOURCE",
    "SKILL",
    "HONORS",
}

BUILTIN_KINDS = {"BASIC"} | LISTS

Kind = Literal[
    "BASIC",
    "SUMMARY",
    "EDU",
    "WORK",
    "INTERN",
    "PROJECT",
    "OPENSOURCE",
    "SKILL",
    "HONORS",
    "CUSTOM",
]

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
