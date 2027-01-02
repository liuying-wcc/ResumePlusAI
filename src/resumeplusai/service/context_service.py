"""预估下一轮输入，历史按完整问答保留，同一份选择用于保存输入引用。"""

import asyncio

from ..agent.context import ContextBuilder
from ..agent.messages import (
    AssistantMessage,
    MessageHistory,
    SystemMessage,
    ToolMessage,
    ToolRequest,
    UserMessage,
    serialize,
)
from ..business.registry import context_messages, tools_for
from ..core.contracts import ChatError
from ..llm.schema_adapter import adapt_tools
from ..prompts import system_prompt
from ..prompts.templates import append_context_pairs
from ..schema.vo import ContextUsage


def history_messages(rows):
    result = []
    for row in rows:
        if row.role == "user":
            labels = getattr(row, "references", ())
            note = "当时引用了" + "、".join(labels) + "\n" if labels else ""
            result.append(UserMessage(note + row.content))
        elif row.role == "tool":
            result.append(ToolMessage(row.tool_id, row.content))
        else:
            requests = tuple(
                ToolRequest(uid, name, args, i)
                for i, (uid, name, args) in enumerate(getattr(row, "requests", ()))
            )
            result.append(AssistantMessage(row.content, requests))
    return tuple(result)


def messages(req, rows, prompt=None):
    return MessageHistory(
        SystemMessage(system_prompt(req) if prompt is None else prompt),
        history_messages(rows),
        UserMessage(req.text),
    )


def _estimate(
    config, rows, request=None, threshold=0.65, check=True, *, schemas=None, prompt=None
):
    if schemas is None:
        schemas = adapt_tools(config, tools_for(request).schemas())
    builder = ContextBuilder(config, schemas)
    system = serialize(
        SystemMessage(system_prompt(request) if prompt is None else prompt)
    )
    injected_history = append_context_pairs(
        history_messages(rows), context_messages(request)
    )
    history = [serialize(m) for m in injected_history]
    count = builder.count([system, *history])
    allowed = count <= config.limit * threshold
    usage = ContextUsage(
        model=config.code,
        tokens=count,
        limit=config.limit,
        estimated=True,
        allowed=allowed,
    )
    if request is None or not check:
        return usage, rows
    if not allowed:
        raise ChatError("CONTEXT_LIMIT", f"上下文已超过 {threshold:.0%}，请新建会话")

    needed = (
        count
        + builder.additional_tokens([serialize(UserMessage(request.text))])
        + config.output
    )
    if needed > config.limit:
        raise ChatError("CONTEXT_LIMIT", "输入超过模型容量，请缩短内容")
    return usage, rows


async def prepare(config, rows, request, threshold=0.65, *, schemas=None, prompt=None):
    return await asyncio.to_thread(
        _estimate, config, rows, request, threshold, schemas=schemas, prompt=prompt
    )


async def saved_tokens(config, cid, req):
    from ..mapper import message_mapper
    from .run_service import Session

    async with Session() as db:
        rows = await message_mapper.history(db, cid)
    summary, _ = await asyncio.to_thread(_estimate, config, rows, req, check=False)
    return summary.tokens


async def usage(config, rows):
    summary, _ = await asyncio.to_thread(_estimate, config, rows)
    return summary


def next_tokens(builder, state, history_tokens):
    return history_tokens + builder.additional_tokens(
        state.messages.render()[1 + len(state.messages.history) :]
    )


def initial_tokens(config):
    return _estimate(config, [])[0].tokens
