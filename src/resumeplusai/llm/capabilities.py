"""模型输出 JSON 的能力与工具参数的严格约束分开处理。"""


def strict_tools(config):
    return (
        config.provider == "DEEPSEEK"
        and config.model in {"deepseek-flash", "deepseek-v4-pro"}
        and config.url.rstrip("/") == "https://api.deepseek.com/beta"
    )
