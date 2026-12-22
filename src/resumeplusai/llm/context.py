import asyncio
import logging
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

from ..agent.prompts import SYSTEM_PROMPT
from ..core.contracts import ChatError
from ..schema.vo import ContextUsage

TOKENIZER_FILE = Path(__file__).resolve().parents[3] / ".local" / "deepseek-v4.json"
TOKENIZER_HASH = "89085f12ef79460ac5f66d1119325ddfc694b4ab209d80bbd81d35f081dc9614"


@lru_cache(maxsize=1)
def _deepseek_tokenizer():
    try:
        raw = TOKENIZER_FILE.read_bytes()
        if sha256(raw).hexdigest() != TOKENIZER_HASH:
            raise ValueError("unexpected tokenizer digest")
        # tokenizers 1.x 起由编译后的分词器提供 encode，Tokenizer 本身只负责加载与编辑配置。
        return Tokenizer.from_str(raw.decode("utf-8")).compile()
    except Exception as exc:
        logging.warning(
            "DeepSeek tokenizer unavailable, using byte budget (%s)", type(exc).__name__
        )
        return None


def estimate(config, *texts):
    # 分词器只统计正文，消息模板另留空间。最终使用量以本次响应为准。
    if config.provider == "DEEPSEEK" and config.model in {
        "deepseek-flash",
        "deepseek-v4-pro",
    }:
        tokenizer = _deepseek_tokenizer()
        if tokenizer is not None:
            return 32 + sum(
                len(tokenizer.encode(t, add_special_tokens=False).ids) + 16
                for t in texts
            )
    return 32 + sum(len(t.encode("utf-8")) + 16 for t in texts)


def validate(config, *texts):
    if estimate(config, *texts) + config.output > config.limit:
        raise ChatError("CONTEXT_LIMIT", "输入超过模型容量，请缩短内容")


def used_tokens(inputs, outputs, reasoning):
    # 最近一次成功请求的输入已包含此前历史，推理子项不会带入后续上下文。
    if (
        inputs is None
        or outputs is None
        or inputs < 0
        or not 0 <= (reasoning or 0) <= outputs
    ):
        return None
    return inputs + outputs - (reasoning or 0)


async def usage(config, rows, text=None):
    last = next((r for r in reversed(rows) if r.role == "assistant"), None)
    count = (
        used_tokens(last.input_tokens, last.output_tokens, last.reasoning_tokens)
        if last
        else 0
    )
    if last and isinstance(last.context_usage, dict):
        u = last.context_usage
        count = used_tokens(
            u["input_tokens"], u["output_tokens"], u["reasoning_tokens"]
        )
    if text is not None:
        parts = [SYSTEM_PROMPT, *(r.content for r in rows)]
        # 发送时保留本地模型容量保护，绝不把本地估算当成已使用量展示。
        checked = await asyncio.to_thread(estimate, config, *parts)
        if max(checked, count or 0) * 100 > config.limit * 65:
            raise ChatError("CONTEXT_LIMIT", "上下文已超过 65%，请新建会话")
        await asyncio.to_thread(validate, config, *parts, text)
    if count is None:
        return None
    return ContextUsage(
        model=config.code,
        tokens=count,
        limit=config.limit,
        estimated=False,
        allowed=count * 100 <= config.limit * 65,
    )
