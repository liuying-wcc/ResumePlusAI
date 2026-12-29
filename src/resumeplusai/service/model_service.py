from ..core.contracts import ChatError, ModelConfig
from ..core.settings import settings
from ..llm.catalog import get_model, load_catalog
from .context_service import initial_tokens


def get_config(code, settings):
    # TODO: 后续接入本人受保护的本机模型配置和连接验证；现阶段仅读环境密钥，不回显明文。
    model = get_model(code)
    if not model or not model.enabled:
        raise ChatError("MODEL_DISABLED", "模型未启用")
    provider = model.provider
    prefix = provider.lower()
    key = getattr(settings, prefix + "_api_key").get_secret_value().strip()
    if not key or getattr(settings, prefix + "_enabled") is False:
        raise ChatError("MODEL_DISABLED", "模型未启用")
    channel = load_catalog().providers[provider]
    url = getattr(settings, prefix + "_base_url").strip() or channel.base_url
    return ModelConfig(
        code=model.code,
        protocol=channel.protocol,
        provider=provider.value,
        name=model.name,
        model=model.model_id,
        key=key,
        url=url,
        limit=model.context_limit,
        output=model.max_output_tokens,
        timeout=settings.model_timeout_seconds,
    )


def configured(settings):
    result = {}
    for model in load_catalog().models:
        try:
            result[model.code] = get_config(model.code, settings)
        except ChatError as exc:
            if exc.code != "MODEL_DISABLED":
                raise
    return result


def list_models():
    configs = configured(settings)
    preferred = load_catalog().default_model
    default = preferred if preferred in configs else next(iter(configs), None)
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
