import asyncio

from openai import (
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from ..core.contracts import ChatError

HEADERS = {
    "DEEPSEEK": ("x-request-id", "x-ds-trace-id"),
    "QWEN": ("x-request-id", "x-dashscope-request-id"),
    "GLM": ("x-request-id", "x-log-id", "request-id"),
}


def client(config):
    return AsyncOpenAI(
        api_key=config.key, base_url=config.url, timeout=config.timeout, max_retries=0
    )


async def stream(sdk, config, messages, tools, meta):
    try:
        async with asyncio.timeout(config.timeout):
            response = await sdk.chat.completions.create(
                model=config.model,
                messages=messages,
                max_tokens=config.output,
                stream=True,
                stream_options={"include_usage": True},
                **({"tools": tools} if tools else {}),
            )
            async with response:
                headers = response.response.headers
                meta.provider_request_id = next(
                    (
                        headers[k][:255]
                        for k in HEADERS[config.provider]
                        if headers.get(k)
                    ),
                    None,
                )
                async for chunk in response:
                    raw = chunk.model_dump(exclude_none=True)
                    if raw.get("model"):
                        meta.response_model = raw["model"][:128]
                    if raw.get("id"):
                        meta.response_id = raw["id"]
                    if raw.get("usage"):
                        meta.raw_usage.update(extract_counts(raw["usage"]))
                        meta.update_usage(normalize(meta.raw_usage))
                    choice = (raw.get("choices") or [{}])[0]
                    if choice.get("finish_reason"):
                        meta.finish_reason = choice["finish_reason"]
                    yield choice.get("delta") or {}, bool(raw.get("usage"))
    except (APITimeoutError, TimeoutError) as exc:
        raise ChatError("MODEL_TIMEOUT", "模型响应超时") from exc
    except RateLimitError as exc:
        raise ChatError("MODEL_RATE_LIMIT", "模型请求过于频繁，请稍后再试") from exc
    except AuthenticationError as exc:
        raise ChatError("MODEL_AUTH_FAILED", "模型服务认证失败") from exc
    except APIError as exc:
        raise ChatError("MODEL_UNAVAILABLE", "模型服务暂不可用") from exc


def extract_counts(raw):
    # 仅保存计价相关数字，绝不复制请求头、正文或任意供应商对象。
    counts = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "cached_tokens",
        "reasoning_tokens",
    ):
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


def normalize(raw):
    result = {}
    write = raw.get("cache_creation_input_tokens")
    read = raw.get(
        "prompt_cache_hit_tokens",
        raw.get(
            "prompt_tokens_details.cached_tokens",
            raw.get("input_tokens_details.cached_tokens", raw.get("cached_tokens")),
        ),
    )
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
    reasoning = raw.get(
        "completion_tokens_details.reasoning_tokens",
        raw.get("output_tokens_details.reasoning_tokens", raw.get("reasoning_tokens")),
    )
    if output is not None:
        result["output_tokens"] = output
    if "total_tokens" in raw:
        result["total_tokens"] = raw["total_tokens"]
    if read is not None or write is not None:
        result["input_token_details"] = {"cache_read": read, "cache_creation": write}
    if reasoning is not None:
        result["output_token_details"] = {"reasoning": reasoning}
    return result
