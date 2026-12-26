"""把 Runner 的三个保存时机连接到 MySQL。聊天和独立任务共用。"""

from functools import partial

from sqlalchemy.exc import SQLAlchemyError

from ..agent.runner import AgentRunner, RunContext
from ..schema.dto import RunRequest
from . import context_service, run_service


async def prepare_run(req, config, policy, *, ctx, prompt, standalone):
    execution = await run_service.prepare(
        req, config, policy, standalone=standalone, tools=ctx.tools, prompt=prompt
    )
    ctx.execution = execution
    ctx.save = partial(run_service.checkpoint, execution, call_id=ctx.call_id)
    ctx.messages = context_service.messages(req, execution.history, prompt)
    return ctx


async def finish_run(req, ctx, snapshot, error):
    try:
        return await run_service.finish(
            ctx.execution, snapshot, ctx.call_id, error, req
        )
    except SQLAlchemyError:
        # 提交回执丢失时只回查终态，避免重复写入。
        return await run_service.recover(ctx.execution, req)


async def run_task(
    req: RunRequest,
    config,
    *,
    prompt: str,
    context: RunContext | None = None,
    runner: AgentRunner | None = None,
    output_type=None,
):
    """执行独立任务。只使用调用方提供的指令、工具和依赖。"""
    if req.conversationId is not None:
        raise ValueError("独立任务不能指定会话")
    ctx = context or RunContext()
    if ctx.state is not None or ctx.execution is not None:
        raise ValueError("每个任务必须使用独立的 RunContext")
    return await (runner or AgentRunner()).run(
        config,
        prepare=partial(prepare_run, req, ctx=ctx, prompt=prompt, standalone=True),
        finish=partial(finish_run, req),
        output_type=output_type,
    )
