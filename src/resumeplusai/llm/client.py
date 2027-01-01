import asyncio
import time

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from ..core.contracts import ChatError

HEADERS = {
    "DEEPSEEK": ("x-request-id", "x-ds-trace-id"),
    "QWEN": ("x-request-id", "x-dashscope-request-id"),
    "GLM": ("x-request-id", "x-log-id", "request-id"),
    "OPENAI": ("x-request-id", "openai-processing-ms"),
    "KIMI": ("x-request-id", "msh-request-id"),
    "DOUBAO": ("x-request-id", "x-tt-logid"),
}
DEFAULT_HEADERS = ("x-request-id", "request-id")


def client(config):
    return AsyncOpenAI(
        api_key=config.key, base_url=config.url, timeout=config.timeout, max_retries=0
    )


async def probe(config, timeout_seconds: int = 15) -> dict:
    """手动触发的单模型轻量连接探测（max_tokens=1、非流式、绝不写入业务表）。"""
    started = time.perf_counter()
    sdk = AsyncOpenAI(
        api_key=config.key,
        base_url=config.url,
        timeout=timeout_seconds,
        max_retries=0,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            await sdk.chat.completions.create(
                model=config.model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
                stream=False,
            )
        elapsed = int((time.perf_counter() - started) * 1000)
        return {"ok": True, "latencyMs": elapsed, "errorCode": None, "errorMessage": None}
    except (APITimeoutError, TimeoutError):
        return _probe_error(started, "MODEL_TIMEOUT", "连接超时，请检查网络或接口地址")
    except AuthenticationError:
        return _probe_error(started, "MODEL_AUTH_FAILED", "API Key 认证失败，请检查密钥是否有效")
    except PermissionDeniedError:
        return _probe_error(started, "MODEL_AUTH_FAILED", "账号无权访问该模型或接口")
    except NotFoundError:
        return _probe_error(started, "MODEL_NOT_FOUND", "接口地址无效或模型标识不存在")
    except RateLimitError:
        return _probe_error(started, "MODEL_RATE_LIMIT", "触发供应商限流或账户余额不足")
    except BadRequestError:
        return _probe_error(
            started, "MODEL_INVALID_REQUEST", "请求被供应商拒绝，请检查模型标识与 OpenAI 兼容协议"
        )
    except APIConnectionError:
        return _probe_error(started, "MODEL_UNAVAILABLE", "无法连接到接口地址，请检查域名与网络")
    except APIError:
        return _probe_error(started, "MODEL_UNAVAILABLE", "模型服务返回异常，请稍后重试")
    finally:
        await sdk.close()


def _probe_error(started: float, code: str, message: str) -> dict:
    return {
        "ok": False,
        "latencyMs": int((time.perf_counter() - started) * 1000),
        "errorCode": code,
        "errorMessage": message,
    }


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
                header_keys = HEADERS.get(config.provider, DEFAULT_HEADERS)
                meta.provider_request_id = next(
                    (headers[k][:255] for k in header_keys if headers.get(k)),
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
