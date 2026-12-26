"""组装单次模型调用的流式分片。"""

from contextlib import aclosing
from datetime import UTC, datetime

from ..core.contracts import ChatError, StreamDelta
from . import client
from .pricing import apply_pricing


def collect_tool_delta(parts, piece, argument_limit=lambda name: 4096):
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
    part = parts.setdefault(index, {"name": "", "args": "", "id": ""})
    for key, value in (
        ("id", piece.get("id")),
        ("name", fn.get("name")),
        ("args", fn.get("arguments")),
    ):
        if value is None:
            continue
        if not isinstance(value, str):
            raise ChatError("TOOL_ARGUMENT", "工具分片类型无效")
        limit = argument_limit(part["name"])
        if len(part[key]) + len(value) > (limit if key == "args" else 255):
            if key != "args":
                raise ChatError("TOOL_ARGUMENT", "工具标识无效")
            raise ChatError("TOOL_LIMIT", "本轮工具请求超出限制")
        part[key] += value


async def generate(sdk, config, messages, schemas, output, parts, argument_limit):
    started = datetime.now(UTC)
    apply_pricing(config, output, started)
    async with aclosing(
        client.stream(sdk, config, messages, schemas, output.metadata)
    ) as chunks:
        async for chunk, has_usage in chunks:
            if has_usage:
                apply_pricing(config, output, started)
            for piece in chunk.get("tool_calls") or []:
                if not schemas:
                    # 耗尽流以取得用量，丢弃禁止调用的参数。
                    parts[0] = {}
                    continue
                collect_tool_delta(parts, piece, argument_limit)
            thinking = chunk.get("reasoning_content")
            if isinstance(thinking, str) and thinking and not output.length:
                yield StreamDelta("thinking_delta", thinking)
            content = chunk.get("content")
            if isinstance(content, str) and content:
                output.append(content)
                yield StreamDelta("text", content)
