from ..core.enums import ModelProvider
from ..core.exceptions import ChatError
from ..pricing.catalog import get_model, load_catalog
from ..schemas.model import ModelConfig
from .deepseek import DeepSeekAdapter
from .glm import GlmAdapter
from .qwen import QwenAdapter

ADAPTERS = {
    ModelProvider.QWEN: QwenAdapter,
    ModelProvider.DEEPSEEK: DeepSeekAdapter,
    ModelProvider.GLM: GlmAdapter,
}


def get_adapter(code, settings):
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
    return ADAPTERS[provider](ModelConfig(
        code=model.code, protocol=channel.protocol, provider=provider.value, name=model.name, model=model.model_id,
        key=key, url=url, limit=model.context_limit, output=model.max_output_tokens,
        timeout=settings.model_timeout_seconds,
    ))


def configured(settings):
    result = {}
    for model in load_catalog().models:
        try:
            result[model.code] = get_adapter(model.code, settings)
        except ChatError as exc:
            if exc.code != "MODEL_DISABLED":
                raise
    return result
