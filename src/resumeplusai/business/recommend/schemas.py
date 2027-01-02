"""分步推荐 9 大标准模块结构化输出 Schema 与路线 B moduleData 转换器。"""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..resume.rich_text import html

PriorityTier = Literal["primary", "secondary"]


class RecommendModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class BasicRecommendOutput(RecommendModel):
    position: str = Field("", description="根据目标岗位提炼的精准求职职位名称")
    city: str = Field("", description="结合岗位城市建议的期望城市，无则留空")
    salary: str = Field("", description="结合岗位薪资区间建议的期望薪资，不确定则留空")
    status: str = Field("", description="求职状态建议，不确定则留空")
    rationale: str = Field("", description="简明推荐说明（1–2 句，不超过 45 字）")


class RichItemDraft(RecommendModel):
    sourceId: str | None = Field(None, description="引用的基础简历素材 ID（如有）")
    name: str = Field("", description="技能分组名称（SKILL 必填）")
    priority: PriorityTier = Field("primary", description="重要度：primary=核心要求，secondary=精简加分")
    content: str = Field(..., min_length=1, description="定制后的 Markdown 正文")
    reason: str = Field("", description="简短入选理由（不超过 25 字）")


class RichListRecommendOutput(RecommendModel):
    items: list[RichItemDraft] = Field(default_factory=list)
    missingSkills: list[str] = Field(
        default_factory=list,
        description="仅 SKILL 填写：岗位核心要求中提及但用户素材与前序经历均未体现的关键词（最多 5 项，不写入正文）",
    )
    rationale: str = Field("", description="整体推荐说明（1–2 句，不超过 45 字）")


class EducationDraft(RecommendModel):
    sourceId: str | None = None
    school: str = ""
    major: str = ""
    degree: str = ""
    studyType: str = ""
    startDate: str = ""
    endDate: str = ""
    expectedGraduation: bool = False
    gpa: str = ""
    rank: str = ""
    courses: str = ""
    reason: str = ""


class EducationRecommendOutput(RecommendModel):
    items: list[EducationDraft] = Field(default_factory=list)
    rationale: str = ""


class BulletDraft(RecommendModel):
    id: str | None = Field(None, description="保留原素材 bullet ID；新增可留空")
    content: str = Field(..., min_length=1, description="针对目标岗位润色后的 Markdown 要点")
    selected: bool = Field(True, description="是否建议默认勾选写入正式简历")


class ExperienceDraft(RecommendModel):
    sourceId: str | None = None
    priority: PriorityTier = Field("primary", description="重要度：primary=重点匹配，secondary=辅助加分")
    company: str = ""
    role: str = ""
    department: str = ""
    startDate: str = ""
    endDate: str = ""
    isCurrent: bool = False
    techStack: list[str] = Field(default_factory=list)
    bullets: list[BulletDraft] = Field(default_factory=list)
    reason: str = Field("", description="简短匹配要点（不超过 25 字）")


class ExperienceRecommendOutput(RecommendModel):
    items: list[ExperienceDraft] = Field(default_factory=list)
    rationale: str = Field("", description="整体推荐说明（1–2 句，不超过 45 字）")


class ProjectDraft(RecommendModel):
    sourceId: str | None = None
    priority: PriorityTier = Field("primary", description="重要度：primary=重点匹配，secondary=辅助加分")
    name: str = ""
    role: str = ""
    startDate: str = ""
    endDate: str = ""
    isCurrent: bool = False
    link: str = ""
    techStack: list[str] = Field(default_factory=list)
    description: str = ""
    highlights: list[BulletDraft] = Field(default_factory=list)
    reason: str = Field("", description="简短匹配要点（不超过 25 字）")


class ProjectRecommendOutput(RecommendModel):
    items: list[ProjectDraft] = Field(default_factory=list)
    rationale: str = Field("", description="整体推荐说明（1–2 句，不超过 45 字）")


class OpensourceDraft(RecommendModel):
    sourceId: str | None = None
    projectName: str = ""
    date: str = ""
    projectUrl: str = ""
    contributionUrl: str = ""
    description: str = ""
    reason: str = ""


class OpensourceRecommendOutput(RecommendModel):
    items: list[OpensourceDraft] = Field(default_factory=list)
    rationale: str = ""


OUTPUT_MODELS: dict[str, type[RecommendModel]] = {
    "BASIC": BasicRecommendOutput,
    "SUMMARY": RichListRecommendOutput,
    "EDU": EducationRecommendOutput,
    "WORK": ExperienceRecommendOutput,
    "INTERN": ExperienceRecommendOutput,
    "PROJECT": ProjectRecommendOutput,
    "OPENSOURCE": OpensourceRecommendOutput,
    "SKILL": RichListRecommendOutput,
    "HONORS": RichListRecommendOutput,
}


def _gen_item_id(existing: str | None = None) -> str:
    if existing and existing.strip() and len(existing.strip()) <= 64:
        return existing.strip()
    return f"item-{uuid.uuid4().hex[:12]}"


def _convert_bullets(bullets: list[BulletDraft]) -> list[dict[str, Any]]:
    non_empty = [b for b in bullets if b.content and b.content.strip()]
    # 只保留建议写入的要点；若模型误将全部要点标为 False 则保底保留全部避免卡片空白
    selected_only = [b for b in non_empty if b.selected]
    effective = selected_only or non_empty
    return [
        {
            "id": _gen_item_id(b.id),
            "content": html(b.content),
            "selected": True,
        }
        for b in effective
    ]


def to_module_payload(module_type: str, output: RecommendModel) -> dict[str, Any]:
    """将结构化输出转换为对齐路线 B ModuleDocuments 契约的可直接预览/编辑数据结构。"""
    if module_type == "BASIC":
        assert isinstance(output, BasicRecommendOutput)
        return {
            "intent": {
                "position": output.position.strip(),
                "city": output.city.strip(),
                "salary": output.salary.strip(),
                "status": output.status.strip(),
            }
        }

    if module_type in ("SUMMARY", "SKILL", "HONORS"):
        assert isinstance(output, RichListRecommendOutput)
        items = []
        for draft in output.items:
            row: dict[str, Any] = {
                "id": _gen_item_id(),
                "content": html(draft.content),
            }
            if module_type == "SKILL":
                if draft.name.strip():
                    row["name"] = draft.name.strip()
                row["priority"] = draft.priority
            if draft.sourceId:
                row["sourceId"] = draft.sourceId
            if draft.reason:
                row["reason"] = draft.reason.strip()
            items.append(row)
        return {"items": items}

    if module_type == "EDU":
        assert isinstance(output, EducationRecommendOutput)
        return {
            "items": [
                {
                    "school": d.school.strip(),
                    "major": d.major.strip(),
                    "degree": d.degree.strip(),
                    "studyType": d.studyType.strip(),
                    "startDate": d.startDate.strip(),
                    "endDate": d.endDate.strip(),
                    "expectedGraduation": bool(d.expectedGraduation),
                    "gpa": d.gpa.strip(),
                    "rank": d.rank.strip(),
                    "courses": d.courses.strip(),
                    **({"sourceId": d.sourceId} if d.sourceId else {}),
                    **({"reason": d.reason.strip()} if d.reason else {}),
                }
                for d in output.items
            ]
        }

    if module_type in ("WORK", "INTERN"):
        assert isinstance(output, ExperienceRecommendOutput)
        return {
            "items": [
                {
                    "company": d.company.strip(),
                    "role": d.role.strip(),
                    "department": d.department.strip(),
                    "startDate": d.startDate.strip(),
                    "endDate": "" if d.isCurrent else d.endDate.strip(),
                    "isCurrent": bool(d.isCurrent),
                    "priority": d.priority,
                    "techStack": [t.strip() for t in d.techStack if t.strip()][:30],
                    "bullets": _convert_bullets(d.bullets),
                    **({"sourceId": d.sourceId} if d.sourceId else {}),
                    **({"reason": d.reason.strip()} if d.reason else {}),
                }
                for d in output.items
            ]
        }

    if module_type == "PROJECT":
        assert isinstance(output, ProjectRecommendOutput)
        return {
            "items": [
                {
                    "name": d.name.strip(),
                    "role": d.role.strip(),
                    "startDate": d.startDate.strip(),
                    "endDate": "" if d.isCurrent else d.endDate.strip(),
                    "isCurrent": bool(d.isCurrent),
                    "priority": d.priority,
                    "link": d.link.strip(),
                    "techStack": [t.strip() for t in d.techStack if t.strip()][:30],
                    "description": d.description.strip(),
                    "highlights": _convert_bullets(d.highlights),
                    **({"sourceId": d.sourceId} if d.sourceId else {}),
                    **({"reason": d.reason.strip()} if d.reason else {}),
                }
                for d in output.items
            ]
        }

    if module_type == "OPENSOURCE":
        assert isinstance(output, OpensourceRecommendOutput)
        return {
            "items": [
                {
                    "projectName": d.projectName.strip(),
                    "date": d.date.strip(),
                    "projectUrl": d.projectUrl.strip(),
                    "contributionUrl": d.contributionUrl.strip(),
                    "description": html(d.description) if d.description.strip() else "",
                    **({"sourceId": d.sourceId} if d.sourceId else {}),
                    **({"reason": d.reason.strip()} if d.reason else {}),
                }
                for d in output.items
            ]
        }

    raise ValueError(f"不支持的推荐模块类型：{module_type}")
