"""基础简历 8 类内容素材只读工具（不含个人信息 info，零写工具）。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...agent.tools.context import Correction, ToolContext
from ...agent.tools.registry import tool
from ..resume.reader import visible_fields
from .client import ProfileAccessDenied, ProfileClient

ProfileCategory = Literal[
    "summary",
    "education",
    "work",
    "intern",
    "project",
    "skills",
    "honors",
    "opensource",
]

CATEGORY_TO_MODULE = {
    "summary": "SUMMARY",
    "education": "EDU",
    "work": "WORK",
    "intern": "INTERN",
    "project": "PROJECT",
    "skills": "SKILL",
    "honors": "HONORS",
    "opensource": "OPENSOURCE",
}


class ReadProfileItemsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    categories: list[ProfileCategory] | None = Field(
        None,
        description=(
            "按需读取的基础简历素材分类列表（可选：summary 个人总结、education 教育经历、"
            "work 工作经历、intern 实习经历、project 项目经历、skills 专业技能、"
            "honors 荣誉与证书、opensource 开源贡献）；省略则读取全部 8 类内容素材。"
        ),
    )


class ReadProfileItemsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: dict[str, list[dict]] = Field(
        description="按素材分类分组的只读脱敏素材列表（正文已转为 Markdown）"
    )
    totalCount: int = Field(ge=0, description="返回的素材总条数")


def _summarize(result: ReadProfileItemsResult) -> dict:
    return {"sections": result.totalCount}


@tool(title="读取基础简历素材", parallel=True, read_only=True, summary=_summarize)
async def read_profile_items(
    ctx: ToolContext, args: ReadProfileItemsArgs
) -> ReadProfileItemsResult | Correction:
    """只读查询用户在「基础简历」中沉淀的经历、项目、技能、开源、教育等历史素材，用于补全或对齐正式简历。"""
    client = ctx.require(ProfileClient)
    try:
        async with ctx.limit:
            grouped = await client.read_items(args.categories)
    except ProfileAccessDenied as exc:
        return Correction.for_error(exc.code, str(exc))

    projected: dict[str, list[dict]] = {}
    total = 0
    for cat, entries in grouped.items():
        module_kind = CATEGORY_TO_MODULE.get(cat)
        if not module_kind or not isinstance(entries, list):
            continue
        cleaned_list = []
        for entry in entries:
            data = entry.get("data") if isinstance(entry, dict) else None
            if isinstance(data, dict):
                cleaned_list.append(visible_fields(module_kind, data))
        projected[cat] = cleaned_list
        total += len(cleaned_list)
    return ReadProfileItemsResult(items=projected, totalCount=total)
