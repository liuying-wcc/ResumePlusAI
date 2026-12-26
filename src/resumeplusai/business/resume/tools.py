from ...agent.tools.context import Correction, ToolContext
from ...agent.tools.registry import tool
from .editor import InvalidEdit
from .operations import EditResumeArgs
from .results import EditResumeResult, ReadResumeResult
from .schemas import LABELS, ReadResumeSectionArgs
from .workspace import ResumeWorkspace


def section_count(result: ReadResumeResult) -> dict:
    return {} if result.suggestion else {"sections": len(result.sections)}


@tool(title="读取完整简历", parallel=True, read_only=True, summary=section_count)
async def read_resume(ctx: ToolContext) -> ReadResumeResult:
    """读取当前简历的全部可见模块、条目及本轮引用标识。"""
    return await ctx.require(ResumeWorkspace).read(ctx.limit)


@tool(
    title=lambda args: (
        "读取修改建议"
        if (args.get("target") or "").startswith("suggestion_")
        else "读取" + LABELS.get(args.get("sectionType"), "简历模块")
    ),
    parallel=True,
    read_only=True,
    summary=section_count,
)
async def read_resume_section(
    ctx: ToolContext, args: ReadResumeSectionArgs
) -> ReadResumeResult | Correction:
    """按类型、标识或自定义标题读取简历，可指定条目序号，多个条件同时生效。也可用建议标识单独读取未采纳建议。"""
    result = await ctx.require(ResumeWorkspace).read(ctx.limit, args)
    if not result.sections and not result.suggestion:
        return Correction.for_error(
            "TARGET_NOT_FOUND", "请核对模块和序号，必要时读取完整简历。"
        )
    return result


@tool(title="修改简历", argument_limit=65536)
async def edit_resume(
    ctx: ToolContext, args: EditResumeArgs
) -> EditResumeResult | Correction:
    """新增、修改、删除或重排简历内容。连续编辑累积为一批模块建议，由用户决定是否应用。"""
    try:
        return await ctx.require(ResumeWorkspace).edit(ctx.limit, args)
    except InvalidEdit as exc:
        return Correction.for_error(exc.code, str(exc))
