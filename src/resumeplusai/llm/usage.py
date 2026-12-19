from langchain_core.messages import AIMessageChunk

from ..schemas.model import ModelMetadata
from .base import Adapter


def collect(chunk: AIMessageChunk, details: ModelMetadata, adapter: Adapter) -> bool:
    meta = chunk.response_metadata
    if meta.get("model_name") or meta.get("model"):
        details.response_model = str(meta.get("model_name") or meta["model"])[:128]
    headers = meta.get("headers") or {}
    for key in adapter.headers:
        if headers.get(key):
            details.provider_request_id = headers[key][:255]
            break
    if meta.get("id"):
        details.response_id = meta["id"]
    elif chunk.id and not chunk.id.startswith(("lc_", "run-")):
        details.response_id = chunk.id
    if meta.get("finish_reason"):
        details.finish_reason = meta["finish_reason"]
    raw = meta.get("provider_usage") or meta.get("token_usage") or meta.get("usage")
    if isinstance(raw, dict) and raw:
        protocol = adapter.config.protocol
        details.raw_usage.update(extract_counts(raw))
        normalized = normalize(details.raw_usage, protocol)
        if normalized:
            details.update_usage(normalized)
            return True
    if chunk.usage_metadata:
        details.update_usage(chunk.usage_metadata)
        return True
    return False


def extract_counts(raw):
    # 仅保存计价相关数字，绝不复制请求头、正文或任意供应商对象。
    counts = {}
    for key in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens",
                "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
                "cache_read_input_tokens", "cache_creation_input_tokens", "cached_tokens",
                "reasoning_tokens"):
        if type(raw.get(key)) is int:
            counts[key] = raw[key]
    for prefix in ("prompt", "completion", "input", "output"):
        key = prefix + "_tokens_details"
        detail = raw.get(key)
        if isinstance(detail, dict):
            for field in ("cached_tokens", "reasoning_tokens"):
                if type(detail.get(field)) is int:
                    counts[key + "." + field] = detail[field]
    return counts


def normalize(raw, protocol):
    result = {}
    if protocol == "anthropic_messages":
        read = raw.get("cache_read_input_tokens")
        write = raw.get("cache_creation_input_tokens")
        ordinary = raw.get("input_tokens")
        if None not in (ordinary, read, write):
            result["input_tokens"] = ordinary + read + write
    else:
        write = raw.get("cache_creation_input_tokens")
        read = raw.get("prompt_cache_hit_tokens", raw.get("prompt_tokens_details.cached_tokens",
                       raw.get("input_tokens_details.cached_tokens", raw.get("cached_tokens"))))
        count = raw.get("prompt_tokens", raw.get("input_tokens"))
        miss = raw.get("prompt_cache_miss_tokens")
        if miss is not None:
            if read is None and count is not None:
                read = count - miss
            if count is None and read is not None:
                count = miss + read
        if count is not None:
            result["input_tokens"] = count
    output = raw.get("completion_tokens", raw.get("output_tokens"))
    reasoning = raw.get("completion_tokens_details.reasoning_tokens",
                        raw.get("output_tokens_details.reasoning_tokens", raw.get("reasoning_tokens")))
    if output is not None:
        result["output_tokens"] = output
    if "total_tokens" in raw:
        result["total_tokens"] = raw["total_tokens"]
    if read is not None or write is not None:
        result["input_token_details"] = {"cache_read": read, "cache_creation": write}
    if reasoning is not None:
        result["output_token_details"] = {"reasoning": reasoning}
    return result
