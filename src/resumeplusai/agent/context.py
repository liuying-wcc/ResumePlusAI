"""模型输入的构建和容量保护，实际计费用量由各次模型响应提供。"""

import json
from dataclasses import dataclass

from ..core.contracts import ChatError, ModelConfig
from ..llm.context import estimate
from .messages import MessageHistory


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass
class ContextBuilder:
    config: ModelConfig
    schemas: list[dict]

    def count(self, messages: list[dict], *, final=False) -> int:
        parts = [_json(item) for item in messages]
        if self.schemas and not final:
            parts.append(_json(self.schemas))
        return estimate(self.config, *parts)

    def additional_tokens(self, messages: list[dict]) -> int:
        # 分词器逐条计算消息，扣除每次请求的固定开销。
        return self.count(messages, final=True) - self.count([], final=True)

    def build(self, history: MessageHistory, *, final: bool, reminder: str = ""):
        messages = history.render(reminder)
        if self.count(messages, final=final) + self.config.output > self.config.limit:
            raise ChatError("CONTEXT_LIMIT", "输入超过模型容量，请缩短内容")
        return messages, None if final else self.schemas or None
