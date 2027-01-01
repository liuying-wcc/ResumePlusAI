"""从 Java 内部受保护接口实时解析启用模型，兼容内置供应商 .env 密钥回退，并提供单模型连接探测。"""

import asyncio

from ..core.contracts import ChatError, ModelConfig
from ..core.settings import settings
from ..infrastructure import java_client
from ..llm import client as llm_client
from ..schema.dto import ModelTestRequest
from .context_service import initial_tokens

BUILTIN_ENV_PROVIDERS = ("DEEPSEEK", "QWEN", "GLM")


def _resolve_env_key(provider_code: str, cfg=settings) -> str:
    if provider_code not in BUILTIN_ENV_PROVIDERS:
        return ""
    prefix = provider_code.lower()
    if getattr(cfg, prefix + "_enabled", None) is False:
        return ""
    secret = getattr(cfg, prefix + "_api_key", None)
    return secret.get_secret_value().strip() if secret else ""


def env_status(cfg=settings) -> dict:
    """仅向 Java 返回内置供应商的环境变量密钥配置布尔态，绝不返回明文。"""
    return {
        "providers": {
            code: bool(_resolve_env_key(code, cfg)) for code in BUILTIN_ENV_PROVIDERS
        }
    }


async def load_runtime_models(
    user_id: int | None = None, cfg=settings
) -> tuple[str | None, dict[str, ModelConfig]]:
    params = {"userId": user_id} if user_id is not None else None
    async with java_client.java.connection() as client:
        try:
            data = await java_client.request(
                client, "GET", "models/runtime", params=params
            )
        except TimeoutError as exc:
            raise ChatError("AI_UNAVAILABLE", "无法读取模型配置，请稍后重试") from exc

    default_code = data.get("defaultModelCode")
    configs: dict[str, ModelConfig] = {}
    for item in data.get("models") or []:
        provider_code = item["providerCode"]
        db_key = (item.get("apiKey") or "").strip()
        key = db_key or (
            _resolve_env_key(provider_code, cfg)
            if item.get("builtinProvider")
            else ""
        )
        if not key:
            continue
        code = item["modelCode"]
        configs[code] = ModelConfig(
            code=code,
            protocol=item.get("protocol") or "openai_chat",
            provider=provider_code,
            name=item["modelName"],
            model=item["modelId"],
            key=key,
            url=item["baseUrl"],
            limit=int(item["contextLimit"]),
            output=int(item["maxOutputTokens"]),
            timeout=cfg.model_timeout_seconds,
        )
    return default_code, configs


async def configured(
    user_id: int | None = None, cfg=settings
) -> dict[str, ModelConfig]:
    _, configs = await load_runtime_models(user_id, cfg)
    return configs


async def get_config(
    code: str, user_id: int | None = None, cfg=settings
) -> ModelConfig:
    _, configs = await load_runtime_models(user_id, cfg)
    config = configs.get(code)
    if config is None:
        raise ChatError("MODEL_DISABLED", "模型未启用或未配置可用密钥")
    return config


async def list_models(user_id: int | None = None, cfg=settings) -> dict:
    preferred, configs = await load_runtime_models(user_id, cfg)
    default = preferred if preferred in configs else next(iter(configs), None)

    def _build() -> dict:
        return {
            "models": [
                {
                    "modelCode": code,
                    "modelName": config.name,
                    "contextLimit": config.limit,
                    "initialTokens": initial_tokens(config),
                    "defaultModel": code == default,
                }
                for code, config in configs.items()
            ]
        }

    return await asyncio.to_thread(_build)


async def test_connection(req: ModelTestRequest, cfg=settings) -> dict:
    key = (req.apiKey or "").strip()
    if not key and req.builtinProvider:
        key = _resolve_env_key(req.providerCode, cfg)
    if not key:
        return {
            "ok": False,
            "latencyMs": None,
            "errorCode": "MODEL_KEY_MISSING",
            "errorMessage": "请先配置该供应商的 API Key",
        }
    probe_config = ModelConfig(
        code="PROBE",
        protocol=req.protocol or "openai_chat",
        provider=req.providerCode,
        name=req.modelId,
        model=req.modelId,
        key=key,
        url=req.baseUrl,
        limit=128000,
        output=1,
        timeout=15,
    )
    return await llm_client.probe(probe_config, timeout_seconds=15)
