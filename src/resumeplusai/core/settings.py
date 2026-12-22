from pathlib import Path

from pydantic import AliasChoices, Field, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # IDE 与命令行的工作目录可能不同，始终读取本项目的本地配置。
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8-sig",
        env_ignore_empty=True,
        hide_input_in_errors=True,
        populate_by_name=True,
        extra="ignore",
    )

    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: PositiveInt = 8000
    log_level: str = "INFO"

    db_host: str = "127.0.0.1"
    db_port: PositiveInt = 3306
    db_name: str = ""
    db_username: str = ""
    db_password: SecretStr = SecretStr("")
    db_server_public_key: Path | None = None
    db_pool_size: PositiveInt = 10
    db_max_overflow: PositiveInt = 20
    db_pool_recycle: PositiveInt = 1800

    java_base_url: str = "http://127.0.0.1:8080"
    java_connect_timeout: PositiveInt = 5
    java_read_timeout: PositiveInt = 15
    internal_service_token: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices(
            "AI_INTERNAL_SERVICE_TOKEN", "INTERNAL_SERVICE_TOKEN"
        ),
    )

    # 省略开关时按密钥启用。具体模型和价格在 config/model_pricing.yaml 中配置。
    qwen_enabled: bool | None = None
    qwen_api_key: SecretStr = SecretStr("")
    qwen_base_url: str = ""

    deepseek_enabled: bool | None = None
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = ""

    glm_enabled: bool | None = None
    glm_api_key: SecretStr = SecretStr("")
    glm_base_url: str = ""

    model_timeout_seconds: PositiveInt = 120
    chat_timeout_seconds: PositiveInt = 180
    sse_heartbeat_seconds: PositiveInt = 15
    chat_disconnect_grace_seconds: PositiveInt = 5
    message_flush_interval_ms: PositiveInt = 500

    @field_validator("internal_service_token")
    @classmethod
    def check_service_token(cls, value: SecretStr) -> SecretStr:
        token = value.get_secret_value()
        if token and (
            not token.isascii() or not token.isprintable() or token != token.strip()
        ):
            raise ValueError("内部服务令牌须为可打印的 ASCII 字符，首尾不能有空格")
        return value


settings = Settings()
