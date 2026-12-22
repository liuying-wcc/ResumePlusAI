import asyncio

from ....resume.editor import InvalidEdit, plan_edit
from ....resume.operations import EditResumeArgs
from ....resume.reader import read
from ....resume.references import Snapshot
from ....resume.responses import ReadResumeResponse, SubmitResumeResponse
from ....resume.results import EditResumeResult, ReadResumeResult
from ....resume.schemas import LABELS, ReadResumeSectionArgs
from ..context import TOOL_TIMEOUT, Correction, ToolContext
from ..registry import tool

CORRECTIONS = {
    "INVALID_ENTRY": "请核对目标模块、条目和字段类型。",
    "INVALID_SECTION": "检查模块类型、名称和排列，同类原生模块只保留一个。",
    "PROTECTED_VALUE": "原字段含脱敏信息，保留原有脱敏标记及顺序，或改为编辑其他字段。",
    "INVALID_MARKUP": "请使用普通文本或 Markdown 标题、列表、强调和段落。",
}


async def request(client, method, path, **kwargs):
    response = await client.request(method, "/internal/ai/" + path, **kwargs)
    response.raise_for_status()
    result = response.json()
    if (
        path == "tools/submit-resume-patch"
        and result.get("code") == 422
        and result.get("message") in CORRECTIONS
    ):
        return {"rejected": result["message"]}
    if result.get("code") != 200:
        raise ValueError("内部服务返回结果无法确认")
    return result["data"]


def query(ctx):
    req = ctx.request
    return {
        "userId": str(req.userId),
        "resumeId": str(req.resumeId),
        "requestId": str(req.requestId),
        "versionId": req.versionId,
        "baseHash": req.baseHash,
    }


async def snapshot(ctx):
    # 同回合并行读取共用一个快照。仅语义化后的选中内容进入工具记录。
    async with ctx.state.snapshot_lock:
        if ctx.state.snapshot is None:
            async with ctx.limit, asyncio.timeout(TOOL_TIMEOUT):
                material = await request(
                    ctx.client, "POST", "tools/read-resume", json=query(ctx)
                )
            ctx.state.snapshot = Snapshot.from_rows(
                ReadResumeResponse.model_validate(material).rows()
            )
        return ctx.state.snapshot


@tool(title="读取完整简历", parallel=True, cacheable=True)
async def read_resume(ctx: ToolContext) -> ReadResumeResult:
    """读取当前简历的全部可见模块、条目及本轮引用标识。"""
    return read(await snapshot(ctx))


@tool(
    title=lambda args: "读取" + LABELS.get(args.get("sectionType"), "简历模块"),
    parallel=True,
    cacheable=True,
)
async def read_resume_section(
    ctx: ToolContext, args: ReadResumeSectionArgs
) -> ReadResumeResult | Correction:
    """按模块类型、引用标识或自定义标题读取简历，可指定条目序号。至少提供一种定位条件，多个条件同时生效。"""
    result = read(await snapshot(ctx), args)
    if not result.sections:
        return Correction.for_error(
            "TARGET_NOT_FOUND", "请核对模块和序号，必要时读取完整简历。"
        )
    return result


@tool(title="修改简历", argument_limit=65536)
async def edit_resume(
    ctx: ToolContext, args: EditResumeArgs
) -> EditResumeResult | Correction:
    """新增、修改、删除或重排简历内容。连续编辑累积为同一份候选版本，由用户决定是否应用。"""
    req, result = ctx.request, ctx.state.result
    try:
        plan = plan_edit(await snapshot(ctx), args)
    except InvalidEdit as exc:
        return Correction.for_error(exc.code, str(exc))
    async with asyncio.timeout(TOOL_TIMEOUT):
        raw = await request(
            ctx.client,
            "POST",
            "tools/submit-resume-patch",
            json={"query": query(ctx), "patch": plan.patch},
        )
    response = SubmitResumeResponse.model_validate(raw)
    if response.rejected:
        return Correction.for_error(response.rejected, CORRECTIONS[response.rejected])
    ctx.state.snapshot = plan.commit(None if response.unchanged else response.rows())
    ctx.state.cache.clear()
    if response.unchanged:
        result.candidate = None
        result.original_document = None
        return EditResumeResult(candidateCreated=False, unchanged=True)
    if result.original_document is None:
        result.original_document = response.original
    result.candidate = {
        "resume_id": req.resumeId,
        "base_hash": req.baseHash,
        "document_json": response.document,
        "summary": plan.summary,
    }
    return EditResumeResult(
        candidateCreated=True, unchanged=False, summary=plan.summary
    )
