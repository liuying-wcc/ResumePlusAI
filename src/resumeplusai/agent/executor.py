import asyncio
import json
from contextlib import aclosing
from datetime import UTC, datetime
from uuid import uuid4

from ..core.contracts import ChatError, ModelResult, StreamDelta, now
from ..llm import client
from ..llm.context import validate
from ..llm.pricing import apply_pricing
from ..llm.schema_adapter import adapt_tools
from .ledger import ThinkingClock
from .prompts import FINAL_PROMPT, SYSTEM_PROMPT
from .tools.batch import execute_tools
from .tools.context import ToolState
from .tools.registry import cache_key, discover_tools, parse_calls, registry

MAX_MODEL_CALLS = 10
MAX_TOOLS = 16


def should_finalize(count, requests, cache, recovering=False):
    return (
        count + len(requests) > MAX_TOOLS
        or not recovering
        and all(cache_key(r) in cache for r in requests)
    )


def assistant_message(item, requests, reasoning):
    return dict(
        role="assistant",
        content=item.content or None,
        tool_calls=[
            dict(
                id=r["id"],
                type="function",
                function=dict(
                    name=r["name"], arguments=json.dumps(r["args"], ensure_ascii=False)
                ),
            )
            for r in requests
        ],
        **({"reasoning_content": "".join(reasoning)} if reasoning else {}),
    )


def collect_tool_delta(parts, piece):
    """Validate before accumulating untrusted streaming fields."""
    if not isinstance(piece, dict):
        raise ChatError("TOOL_ARGUMENT", "工具调用格式无效")
    index = piece.get("index")
    if index is None:
        index = 0
    fn = piece.get("function", {})
    if type(index) is not int or index < 0 or not isinstance(fn, dict):
        raise ChatError("TOOL_ARGUMENT", "工具分片无效")
    if index not in parts and len(parts) >= 32:
        raise ChatError("TOOL_LIMIT", "本轮工具请求超出限制")
    part = parts.setdefault(index, dict(name="", args="", id=""))
    for key, value in (
        ("id", piece.get("id")),
        ("name", fn.get("name")),
        ("args", fn.get("arguments")),
    ):
        if value is None:
            continue
        if not isinstance(value, str):
            raise ChatError("TOOL_ARGUMENT", "工具分片类型无效")
        limit = registry.argument_limit(part["name"])
        if len(part[key]) + len(value) > (limit if key == "args" else 255):
            if key != "args":
                raise ChatError("TOOL_ARGUMENT", "工具标识无效")
            raise ChatError("TOOL_LIMIT", "本轮工具请求超出限制")
        part[key] += value


class ModelExecutor:
    """单回合执行器。每个实例只允许消费一次，模型调用前必须提交检查点。"""

    def __init__(self, config, text: str):
        self.config = config
        self.text = text
        self.result = ModelResult()
        self.thinking = ThinkingClock(self.result)
        self.started = False
        self.history = []
        validate(self.config, SYSTEM_PROMPT, text)

    def bind(self, req, execution, feed, initial_id, checkpoint):
        if self.started or hasattr(self, "req"):
            raise RuntimeError("执行器已绑定")
        self.req = req
        self.message_id = execution.assistant
        self.history = execution.history
        self.feed = feed
        self.initial_id = initial_id
        self.checkpoint = checkpoint

    async def stream(self):
        if self.started:
            raise RuntimeError("同一执行器不能重复发起模型请求")
        self.started = True
        async with client.client(self.config) as sdk:
            async with aclosing(self.run(sdk)) as events:
                async for delta in events:
                    yield delta

    async def run(self, sdk):
        discover_tools()
        self.schemas = adapt_tools(self.config, registry.schemas())
        self.model = sdk
        messages = [dict(role="system", content=SYSTEM_PROMPT)]
        messages.extend(dict(role=r.role, content=r.content) for r in self.history)
        messages.append(dict(role="user", content=self.text))
        tools = ToolState(self.req, self.result, self.feed.tool)
        refs = []
        finalize = False
        for number in range(1, MAX_MODEL_CALLS + 1):
            finalize = (
                finalize
                or number == MAX_MODEL_CALLS
                or len(self.result.tools) >= MAX_TOOLS
            )
            if finalize:
                reminder = (
                    "本轮未生成候选版本，请如实说明未完成的修改。"
                    if tools.recovering and self.result.candidate is None
                    else ""
                )
                messages[0] = dict(
                    role="system", content=SYSTEM_PROMPT + FINAL_PROMPT + reminder
                )
            await asyncio.to_thread(
                validate,
                self.config,
                "" if finalize else json.dumps(self.schemas, ensure_ascii=False),
                *(json.dumps(m, ensure_ascii=False, sort_keys=True) for m in messages),
            )
            item = ModelResult()
            self.phase_clock = ThinkingClock(item)
            self.feed.call_no = number
            call = dict(
                call_id=self.initial_id if number == 1 else str(uuid4()),
                call_no=number,
                started_at=now(),
                finished_at=None,
                status="RUNNING",
                result=item,
                requests=[],
                final_only=finalize,
                refs=refs.copy(),
                error_code=None,
            )
            self.result.calls.append(call)
            parts = {}
            reasoning = []
            try:
                await self.checkpoint()
                async with aclosing(
                    self.attempt(messages, item, parts, reasoning, finalize)
                ) as attempt:
                    async for delta in attempt:
                        yield delta
                reason = item.metadata.finish_reason
                if finalize and (parts or reason == "tool_calls"):
                    raise ChatError(
                        "MODEL_LIMIT", "模型未按要求结束工具调用，请缩小问题范围"
                    )
                if parts and reason in ("tool_calls", "stop"):
                    call["requests"] = parse_calls(parts)
                elif reason != "stop" or not item.length:
                    raise ChatError("INCOMPLETE", "模型没有返回完整回答")
                call["status"] = "SUCCEEDED"
            except BaseException as exc:
                call["status"] = (
                    "CANCELLED" if isinstance(exc, asyncio.CancelledError) else "FAILED"
                )
                call["error_code"] = getattr(exc, "code", call["status"])
                raise
            finally:
                call["finished_at"] = now()
                self.thinking.finish()
                self.phase_clock.finish()
                self.feed.end_thinking(str(self.message_id), item.thinking_duration_ms)
            await self.checkpoint()
            if not call["requests"]:
                return
            # 保留已完成的工具消息对，未执行的请求仅进调用明细，不能作为缺少结果的 工具消息 回传。
            if should_finalize(
                len(self.result.tools), call["requests"], tools.cache, tools.recovering
            ):
                if not tools.cache and not tools.recovering:
                    raise ChatError(
                        "TOOL_LIMIT", "本轮工具调用次数已达上限，请缩小问题范围"
                    )
                finalize = True
                continue
            outputs = await execute_tools(
                tools, call, self.checkpoint, MAX_TOOLS - len(self.result.tools)
            )
            messages.append(assistant_message(item, call["requests"], reasoning))
            messages.extend(outputs)
            refs.extend([call["call_id"], *(m["tool_call_id"] for m in outputs)])

    async def attempt(self, messages, item, parts, reasoning, finalize):
        started = datetime.now(UTC)
        apply_pricing(self.config, item, started)
        async with aclosing(
            client.stream(
                self.model,
                self.config,
                messages,
                None if finalize else self.schemas,
                item.metadata,
            )
        ) as chunks:
            async for chunk, has_usage in chunks:
                if has_usage:
                    apply_pricing(self.config, item, started)
                self.result.metadata = item.metadata
                self.result.estimated_cost = item.estimated_cost
                self.result.actual_cost = item.actual_cost
                self.result.currency = item.currency
                self.result.pricing_snapshot = item.pricing_snapshot
                for piece in chunk.get("tool_calls") or []:
                    if finalize:
                        # Keep draining the stream for billing, but discard forbidden arguments.
                        parts[0] = {}
                        continue
                    collect_tool_delta(parts, piece)
                thinking = chunk.get("reasoning_content")
                if isinstance(thinking, str) and thinking and not item.length:
                    reasoning.append(thinking)
                    self.phase_clock.append(thinking)
                    self.thinking.append(thinking)
                    yield StreamDelta("thinking_delta", thinking)
                if isinstance(chunk.get("content"), str) and chunk.get("content"):
                    self.thinking.finish()
                    self.phase_clock.finish()
                    item.append(chunk.get("content"))
                    self.result.append(chunk.get("content"))
                    yield StreamDelta("text", chunk.get("content"))
