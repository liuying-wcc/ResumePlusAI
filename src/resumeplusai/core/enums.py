from enum import StrEnum


class ChatRunStatus(StrEnum):
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SUCCEEDED = "SUCCEEDED"


ACTIVE_RUNS = (ChatRunStatus.PREPARING, ChatRunStatus.RUNNING)


class MessageStatus(StrEnum):
    PENDING = "PENDING"
    STREAMING = "STREAMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ModelProvider(StrEnum):
    GLM = "GLM"
    QWEN = "QWEN"
    DEEPSEEK = "DEEPSEEK"
