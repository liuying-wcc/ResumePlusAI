"""可复用的执行入口。每次运行独立创建状态，持久化和业务依赖由调用方提供。"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from uuid import uuid4

from pydantic import BaseModel

from ..core.contracts import ChatError, ChatRunStatus, Execution, ModelConfig
from .checkpoint import ProgressCheckpointer, ProgressSnapshot
from .context import ContextBuilder
from .events import AgentEvents, EventListeners
from .loop import AgentLoop
from .messages import MessageHistory
from .policy import ExecutionPolicy
from .state import AgentState
from .tools.executor import ToolExecutor
from .tools.registry import ToolRegistry


@dataclass
class RunContext:
    execution: Execution | None = None
    messages: MessageHistory | None = None
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    dependencies: Mapping[type, object] = field(default_factory=dict)
    listeners: list[AgentEvents] = field(default_factory=list)
    final_prompt: Callable[[], str] = str
    save: Callable[[ProgressSnapshot], Awaitable[None]] | None = None
    on_start: Callable[["RunContext"], Awaitable[None]] | None = None
    call_id: str = field(default_factory=lambda: str(uuid4()))
    state: AgentState | None = field(init=False, default=None)


@dataclass(frozen=True)
class AgentResult:
    status: ChatRunStatus
    detail: object | None
    error: ChatError | None
    state: AgentState | None
    context: ContextBuilder | None
    execution: Execution | None
    output: str | BaseModel | None


type Prepare = Callable[[ModelConfig, ExecutionPolicy], Awaitable[RunContext]]
type Finish = Callable[
    [RunContext, ProgressSnapshot | None, ChatError | None],
    Awaitable[tuple[ChatRunStatus, object, str | None]],
]


async def _discard(snapshot: ProgressSnapshot):
    pass


@dataclass(frozen=True)
class AgentRunner:
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)

    async def run(
        self,
        config: ModelConfig,
        *,
        context: RunContext | None = None,
        prepare: Prepare | None = None,
        finish: Finish | None = None,
        error_handler: Callable[[Exception], ChatError] | None = None,
        output_type: type[BaseModel] | None = None,
    ) -> AgentResult:
        if (context is None) == (prepare is None):
            raise ValueError("请提供 context 或 prepare 其中一项")
        ctx = None
        loop = None
        checkpoint = None
        error = None
        events = None
        try:
            async with asyncio.timeout(self.policy.run_timeout_seconds):
                ctx = await prepare(config, self.policy) if prepare else context
                if ctx.state is not None:
                    raise ValueError("RunContext 只能使用一次")
                if ctx.on_start:
                    await ctx.on_start(ctx)
                if ctx.messages is None:
                    raise ValueError("缺少本轮消息")
                execution = ctx.execution
                ctx.state = AgentState(
                    execution.run if execution else 0,
                    execution.conversation if execution else None,
                    ctx.messages,
                )
                checkpoint = ProgressCheckpointer(ctx.state, ctx.save or _discard)
                events = EventListeners(ctx.listeners)
                tools = ToolExecutor(
                    ctx.dependencies,
                    events.tool,
                    checkpoint,
                    tools=ctx.tools,
                    max_parallel=self.policy.max_parallel_tools,
                )
                loop = AgentLoop(
                    config,
                    ctx.state,
                    ctx.call_id,
                    tools,
                    checkpoint,
                    events,
                    ctx.final_prompt,
                    self.policy,
                    output_type,
                )
                events.emit("run_started", ctx.state.run_id)
                if ctx.save:
                    await self._monitor(loop)
                else:
                    await loop.run()
        except (Exception, asyncio.CancelledError) as exc:
            # prepare 未返回时由调用方处理重复请求和准备失败。
            if ctx is None:
                raise
            if isinstance(exc, asyncio.CancelledError):
                error = ChatError("CANCELLED", "生成已停止")
            elif isinstance(exc, TimeoutError):
                error = ChatError("CHAT_TIMEOUT", "本轮执行超时")
            elif isinstance(exc, ChatError):
                error = exc
            else:
                error = (
                    error_handler(exc)
                    if error_handler
                    else ChatError("AI_UNAVAILABLE", "执行服务暂不可用")
                )

        # 收尾在超时范围外完成。即使 on_start 未完成也要释放已取得的执行权。
        detail = None
        if finish:
            snapshot = checkpoint.snapshot() if checkpoint else None
            status, detail, code = await finish(ctx, snapshot, error)
            if status == ChatRunStatus.SUCCEEDED:
                error = None
            elif status == ChatRunStatus.CANCELLED:
                error = ChatError("CANCELLED", "生成已停止")
            elif not error or error.code != code:
                error = ChatError(code or "SAVE_FAILED", "未能完成本轮执行")
        elif error:
            status = (
                ChatRunStatus.CANCELLED
                if error.code == "CANCELLED"
                else ChatRunStatus.FAILED
            )
            if checkpoint and ctx.save and not checkpoint.failed:
                await checkpoint()
        else:
            status = ChatRunStatus.SUCCEEDED
        if ctx.state:
            ctx.state.status = status
        result = AgentResult(
            status,
            detail,
            error,
            ctx.state,
            loop.context if loop else None,
            ctx.execution,
            loop.output if loop and not error else None,
        )
        if events:
            events.emit("run_finished", status)
        return result

    async def _monitor(self, loop: AgentLoop):
        reader = asyncio.create_task(loop.run())
        saved = loop.progress()
        try:
            while not reader.done():
                done, _ = await asyncio.wait(
                    {reader}, timeout=self.policy.flush_interval_ms / 1000
                )
                if done:
                    break
                current = loop.progress()
                if current != saved and await loop.checkpoint(critical=False):
                    saved = current
            await reader
        finally:
            if not reader.done():
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
