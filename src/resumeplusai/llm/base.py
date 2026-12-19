from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel

from .thinking import display_delta
from ..schemas.model import ModelConfig


class Adapter(ABC):
    headers: tuple[str, ...]

    def __init__(self, config: ModelConfig):
        self.config = config

    def options(self):
        c = self.config
        options = {
            "api_key": c.key,
            "model": c.model,
            "streaming": True,
            "stream_usage": True,
            "include_response_headers": True,
            # SDK 不能在同一 callId 下额外发起付费请求。
            "max_retries": 0,
            "timeout": c.timeout,
            "max_tokens": c.output,
            "use_responses_api": False,
        }
        if c.url:
            options["base_url"] = c.url
        return options

    @abstractmethod
    def create(self) -> BaseChatModel:
        """只初始化客户端。实际请求须等调用标识持久化后再发送。"""


class UsageCapture:
    """保留 SDK 转换中会丢失的供应商统计，仅在当前块内传递。"""

    def _get_request_payload(self, input_, *args, **kwargs):
        payload = super()._get_request_payload(input_, *args, **kwargs)
        # 仅回传本轮供应商要求关联工具的推理字段。
        if isinstance(input_, list):
            for source, target in zip(input_,payload.get("messages",[])):
                reasoning = getattr(source,"additional_kwargs",{}).get("reasoning_content")
                if reasoning and target.get("tool_calls"):
                    target["reasoning_content"] = reasoning
        return payload

    def _convert_chunk_to_generation_chunk(self, chunk, *args, **kwargs):
        thinking = display_delta(chunk)
        converted = super()._convert_chunk_to_generation_chunk(chunk, *args, **kwargs)
        if converted and thinking:
            converted.message.response_metadata["display_thinking"] = thinking
        if converted and chunk.get("usage"):
            converted.message.response_metadata["provider_usage"] = chunk["usage"]
        return converted
