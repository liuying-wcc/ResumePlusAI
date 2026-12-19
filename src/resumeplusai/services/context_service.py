import asyncio
from ..schemas.context import ContextUsage
from sqlalchemy import select
from ..models.ai_chat_run import AiChatRun as Run
from ..models.ai_message import AiMessage as Message
from ..prompts.chat_prompt import SYSTEM_PROMPT
from ..llm.token_counter import estimate, validate
from ..core.exceptions import ChatError


async def history(db, cid):
    return (await db.execute(select(Message.id, Message.role, Message.content,
                                    Message.details["contextUsage"].label("context_usage"), Message.input_tokens, Message.output_tokens, Message.reasoning_tokens)
        .join(Run, Run.id == Message.chat_run_id)
        .where(Message.conversation_id == cid, Run.status == "SUCCEEDED",
               Message.role.in_(["user", "assistant"]), Message.status == "COMPLETED")
        .order_by(Message.seq_no))).all()


def used_tokens(inputs, outputs, reasoning):
    # 最近一次成功请求的输入已包含此前历史，推理子项不会带入后续上下文。
    if inputs is None or outputs is None or inputs < 0 or not 0 <= (reasoning or 0) <= outputs:
        return None
    return inputs + outputs - (reasoning or 0)


async def usage(config, rows, text=None):
    last = next((r for r in reversed(rows) if r.role == "assistant"), None)
    count = used_tokens(last.input_tokens, last.output_tokens, last.reasoning_tokens) if last else 0
    if last and isinstance(last.context_usage,dict):
        u = last.context_usage
        count = used_tokens(u["input_tokens"],u["output_tokens"],u["reasoning_tokens"])
    if text is not None:
        parts = [SYSTEM_PROMPT, *(r.content for r in rows)]
        # 发送时保留本地模型容量保护，绝不把本地估算当成已使用量展示。
        checked = await asyncio.to_thread(estimate, config, *parts)
        if max(checked, count or 0) * 100 > config.limit * 65:
            raise ChatError("CONTEXT_LIMIT", "上下文已超过 65%，请新建会话")
        await asyncio.to_thread(validate, config, *parts, text)
    if count is None:
        return None
    return ContextUsage(model=config.code, tokens=count, limit=config.limit, estimated=False,
                        allowed=count * 100 <= config.limit * 65)
