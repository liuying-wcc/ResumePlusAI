"""每次执行独立创建模型循环。所有业务能力和输出通道由应用注入。"""

import asyncio
import json
from collections.abc import Callable
from contextlib import aclosing

from pydantic import BaseModel, ValidationError

from ..core.contracts import ChatError, ChatRunStatus, ModelConfig, now
from ..llm import client
from ..llm.generation import generate
from ..llm.schema_adapter import adapt_tools
from .checkpoint import ProgressCheckpointer
from .clock import ThinkingClock
from .context import ContextBuilder
from .events import AgentEvents
from .messages import AssistantMessage
from .policy import ExecutionPolicy
from .state import AgentState, ModelCall
from .tools.executor import ToolExecutor
from .tools.registry import ToolRegistry, parse_calls


class AgentLoop:
    def __init__(
        self,
        config: ModelConfig,
        state: AgentState,
        initial_id: str,
        tools: ToolExecutor,
        checkpoint: ProgressCheckpointer,
        events: AgentEvents,
        final_prompt: Callable[[], str],
        policy: ExecutionPolicy | None = None,
        output_type: type[BaseModel] | None = None,
    ):
        self.config = config
        self.state = state
        self.initial_id = initial_id
        self.tools = tools
        self.registry: ToolRegistry = tools.tools
        self.context = ContextBuilder(
            config, adapt_tools(config, self.registry.schemas())
        )
        self.checkpoint = checkpoint
        self.events = events
        self.final_prompt = final_prompt
        self.policy = policy or ExecutionPolicy()
        self.clock = None
        self.output_type = output_type
        self.output = None
        self.corrections = 0
        self.format_prompt = (
            "\n最终回答仅输出符合以下 JSON Schema 的 JSON 对象："
            + json.dumps(output_type.model_json_schema(), ensure_ascii=False)
            if output_type
            else ""
        )

    def progress(self):
        if self.clock:
            self.clock.tick()
        state = self.state
        return (
            state.length,
            sum(len(c.output.thinking_content or "") for c in state.model_calls),
            state.thinking_duration_ms,
            state.metadata.snapshot(),
        )

    async def run(self):
        if self.state.status != ChatRunStatus.PREPARING:
            raise RuntimeError("同一执行器不能重复发起模型请求")
        self.state.status = ChatRunStatus.RUNNING
        async with client.client(self.config) as sdk:
            baseline = self.state.messages.baseline()
            baseline[0]["content"] += self.format_prompt
            used = await asyncio.to_thread(self.context.count, baseline)
            if used > self.config.limit * self.policy.context_threshold:
                raise ChatError(
                    "CONTEXT_LIMIT",
                    f"上下文已超过 {self.policy.context_threshold:.0%}，请新建会话",
                )
            await self._loop(sdk)

    async def _loop(self, sdk):
        state = self.state
        finalize = False
        while True:
            finalize = finalize or self.policy.final_call(state)
            reminder = (self.final_prompt() if finalize else "") + self.format_prompt
            messages, schemas = await asyncio.to_thread(
                self.context.build,
                state.messages,
                final=finalize,
                reminder=reminder,
            )
            call = state.start_call(self.initial_id, finalize)
            call.reminder = reminder
            call.structured = bool(self.output_type)
            await self._generate(sdk, call, messages, schemas)
            if call.rejected_requests:
                # 超预算批次仅保留在模型审计明细中，避免产生超额工具记录。
                await self.checkpoint()
                finalize = True
                continue
            if not call.requests:
                state.messages.append_answer(call.output.content)
                if self.output_type:
                    self._validate(call)
                else:
                    self.output = state.content
                await self.checkpoint()
                if call.correction:
                    finalize = True
                    continue
                return
            await self.checkpoint()
            repeats, finalize = self.policy.repeats(state, call, self.registry)
            outcomes = await self.tools.execute(
                call.requests,
                call.call_id,
                call.call_no,
                state.tool_calls,
                repeats=repeats,
            )
            state.messages.append_exchange(
                AssistantMessage(
                    call.output.content,
                    tuple(call.requests),
                    call.output.thinking_content,
                ),
                outcomes,
            )
            call.in_context = True

    def _validate(self, call: ModelCall):
        try:
            self.output = self.output_type.model_validate_json(call.output.content)
        except ValidationError as exc:
            call.status = "FAILED"
            call.error_code = "INVALID_OUTPUT"
            if (
                self.corrections >= self.policy.max_corrections
                or call.call_no >= self.policy.max_model_calls
            ):
                raise ChatError("INVALID_OUTPUT", "模型输出不符合要求") from None
            # 错误消息、字段路径、输入值均可能含敏感数据，仅反馈标准错误分类。
            kinds = sorted(
                {
                    e["type"]
                    for e in exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                }
            )
            call.correction = "请按 JSON Schema 修正上次回答。校验类型：" + ", ".join(
                kinds
            )
            self.state.messages.append_correction(call.correction)
            call.in_context = True
            self.corrections += 1

    async def _generate(self, sdk, call: ModelCall, messages, schemas):
        self.events.begin_call(call.call_no)
        output = call.output
        self.clock = ThinkingClock(output)
        parts = {}
        try:
            # 调用记录提交成功后才允许发出计费请求。
            await self.checkpoint()
            async with (
                asyncio.timeout(self.policy.model_timeout_seconds),
                aclosing(
                    generate(
                        sdk,
                        self.config,
                        messages,
                        schemas,
                        output,
                        parts,
                        self.registry.argument_limit,
                    )
                ) as chunks,
            ):
                async for part in chunks:
                    if part.kind == "thinking_delta":
                        self.clock.append(part.text)
                    elif self.clock.start is not None:
                        self.clock.finish()
                        self.events.end_thinking(output.thinking_duration_ms)
                    if not self.output_type:
                        self.events.delta(part)
            reason = output.metadata.finish_reason
            if (call.final_only or not schemas) and (parts or reason == "tool_calls"):
                raise ChatError(
                    "MODEL_LIMIT", "模型未按要求结束工具调用，请缩小问题范围"
                )
            if parts and reason in ("tool_calls", "stop"):
                call.requests = parse_calls(parts, tools=self.registry)
                if self.policy.over_budget(self.state, call):
                    call.rejected_requests, call.requests = call.requests, []
                    call.error_code = "TOOL_LIMIT"
                    if not self.state.tool_calls:
                        raise ChatError(
                            "TOOL_LIMIT", "本轮工具调用次数已达上限，请缩小问题范围"
                        )
            elif reason != "stop" or not output.length:
                raise ChatError("INCOMPLETE", "模型没有返回完整回答")
            call.status = "SUCCEEDED"
        except TimeoutError:
            call.status = "FAILED"
            call.error_code = "MODEL_TIMEOUT"
            raise ChatError(call.error_code, "模型响应超时") from None
        except BaseException as exc:
            call.status = (
                "CANCELLED" if isinstance(exc, asyncio.CancelledError) else "FAILED"
            )
            call.error_code = getattr(exc, "code", call.status)
            raise
        finally:
            call.finished_at = now()
            self.clock.finish()
            self.events.end_thinking(output.thinking_duration_ms)
