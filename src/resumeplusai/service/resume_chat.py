"""简历聊天入口的业务装配。

- 控制面（SystemMessage）100% 纯静态规则，严禁混入岗位 JD 或引用等业务数据；
- 数据面按业务拆条注入独立交替消息对（岗位上下文、引用材料），用户原话独占末条消息；
- 越界/越狱请求在前置语义路由命中后直接确定性拒答（不调用主模型、不喂攻击文本）。
"""

import asyncio
import logging
from dataclasses import dataclass, field
from functools import partial

from ..agent.runner import RunContext
from ..agent.tools.registry import ToolRegistry
from ..business.registry import build_dependencies, context_messages, tools_for
from ..business.resume.workspace import ResumeWorkspace
from ..core.contracts import ChatError, Execution
from ..core.db import Session
from ..mapper import message_mapper
from ..prompts import final_prompt, resume_chat_system_prompt
from ..prompts.templates import (
    OUT_OF_SCOPE_REPLY,
    append_context_pairs,
    render_user_request,
)
from ..schema.dto import ChatRequest
from . import run_service
from .intent_router import IntentDecision, classify_intent, turn_guidance
from .stored_run import finish_run, prepare_run
from .streaming import StreamEvents, StreamWriter

log = logging.getLogger(__name__)


@dataclass
class ResumeChat:
    req: ChatRequest
    writer: StreamWriter
    decision: IntentDecision = field(
        default_factory=lambda: IntentDecision(intent="EDIT", mixed_off_topic=False),
        init=False,
    )

    async def _recent_turns(self) -> list[tuple[str, str]]:
        if not self.req.conversationId:
            return []
        try:
            async with Session() as db:
                rows = await message_mapper.history(db, self.req.conversationId)
            return [
                (row.role, row.content)
                for row in rows
                if row.role in ("user", "assistant") and row.content
            ][-4:]
        except Exception:  # noqa: BLE001
            return []

    async def classify(self, config) -> IntentDecision:
        recent = await self._recent_turns()
        self.decision = await classify_intent(
            config,
            self.req.text,
            has_references=bool(self.req.references),
            recent_turns=recent,
        )
        return self.decision

    async def short_circuit_refusal(self, config, policy) -> tuple[Execution, dict]:
        """越界/越狱请求零主模型确定性拒答：仍绑定会话、不注入引用、不破坏既有待审建议。"""
        dependencies = build_dependencies(self.req)
        execution = await run_service.prepare(
            self.req,
            config,
            policy,
            tools=ToolRegistry(),
            prompt=resume_chat_system_prompt(self.req),
            standalone=False,
        )
        self.writer.feed.attach(self.req.userId, execution.request)
        self.writer.control.register(self.req.userId, execution.request)
        try:
            workspace = dependencies.get(ResumeWorkspace)
            if workspace is not None:
                await workspace.bind(execution.conversation, [])
            await self.writer.ready(execution)
            self.writer.feed.publish(
                None, OUT_OF_SCOPE_REPLY, str(execution.assistant), "text"
            )
            self.writer.control.begin_finalization()
            detail = await run_service.complete_static_reply(
                execution, OUT_OF_SCOPE_REPLY
            )
            return execution, detail
        except BaseException as exc:
            self.writer.control.begin_finalization()
            err = (
                ChatError("CANCELLED", "生成已停止")
                if isinstance(exc, asyncio.CancelledError)
                else exc
                if isinstance(exc, ChatError)
                else ChatError("AI_UNAVAILABLE", "对话服务暂不可用")
            )
            try:
                await run_service.finish(execution, None, None, err, self.req)
            except Exception as cleanup_exc:  # noqa: BLE001
                log.warning(
                    "short_circuit_refusal cleanup failed type=%s",
                    type(cleanup_exc).__name__,
                )
            raise
        finally:
            self.writer.control.release()

    async def prepare(self, config, policy):
        # 范围内请求使用静态固定工具集与纯静态控制面系统提示词（零业务数据，100% 保住 Prefix Cache）。
        dependencies = build_dependencies(self.req)
        tools = tools_for(self.req)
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
            prompt=resume_chat_system_prompt(self.req),
            standalone=False,
        )

    async def start(self, ctx: RunContext):
        execution = ctx.execution
        self.writer.feed.attach(self.req.userId, execution.request)
        self.writer.control.register(self.req.userId, execution.request)
        ctx.listeners.append(StreamEvents(self.writer.feed, execution.assistant))

        # 数据面按业务拆条注入独立交替消息对：先目标岗位，再本轮引用材料（不污染数据库历史）。
        pairs = list(context_messages(self.req))
        workspace = ctx.dependencies.get(ResumeWorkspace)
        if workspace is not None:
            ref_pair, labels = await workspace.bind(
                execution.conversation, self.req.references
            )
            if labels:
                await run_service.save_references(execution, labels)
            if ref_pair is not None:
                pairs.append(ref_pair)

        ctx.messages.history = append_context_pairs(ctx.messages.history, pairs)
        ctx.messages.user = render_user_request(
            self.req.text, turn_guidance(self.decision)
        )
        await self.writer.ready(execution)

    async def finish(self, ctx: RunContext, snapshot, error):
        self.writer.control.begin_finalization()
        try:
            return await finish_run(self.req, ctx, snapshot, error)
        finally:
            self.writer.control.release()
