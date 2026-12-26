"""简历聊天入口的业务装配。Runner 不依赖简历、数据库或 SSE。"""

from dataclasses import dataclass
from functools import partial

from ..agent.messages import UserMessage
from ..agent.runner import RunContext
from ..business.registry import build_dependencies, tools_for
from ..business.resume.module import TOOL_NAMES
from ..business.resume.workspace import ResumeWorkspace
from ..prompts import final_prompt, system_prompt
from ..schema.dto import ChatRequest
from . import run_service
from .stored_run import finish_run, prepare_run
from .streaming import StreamEvents, StreamWriter


@dataclass
class ResumeChat:
    req: ChatRequest
    writer: StreamWriter

    async def prepare(self, config, policy):
        dependencies = build_dependencies(self.req)
        tools = tools_for(self.req, TOOL_NAMES)
        ctx = RunContext(
            tools=tools,
            dependencies=dependencies,
            final_prompt=partial(final_prompt, self.req, dependencies),
            on_start=self.start,
        )
        return await prepare_run(
            self.req,
            config,
            policy,
            ctx=ctx,
            prompt=system_prompt(self.req),
            standalone=False,
        )

    async def start(self, ctx: RunContext):
        execution = ctx.execution
        self.writer.feed.attach(self.req.userId, execution.request)
        self.writer.control.register(self.req.userId, execution.request)
        ctx.listeners.append(StreamEvents(self.writer.feed, execution.assistant))
        workspace = ctx.dependencies[ResumeWorkspace]
        material, labels = await workspace.bind(
            execution.conversation, self.req.references
        )
        if labels:
            await run_service.save_references(execution, labels)
        if material:
            ctx.messages.user = UserMessage(material + "\n用户要求：\n" + self.req.text)
        await self.writer.ready(execution)

    async def finish(self, ctx: RunContext, snapshot, error):
        self.writer.control.begin_finalization()
        try:
            return await finish_run(self.req, ctx, snapshot, error)
        finally:
            self.writer.control.release()
