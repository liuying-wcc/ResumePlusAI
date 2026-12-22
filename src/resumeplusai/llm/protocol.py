"""Chat Completions 函数工具的出站协议，仅声明 API 接受的字段。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(
        description="模型调用时使用的函数名", pattern=r"^[a-zA-Z0-9_-]{1,64}$"
    )
    description: str = Field(min_length=1, description="工具用途及适用场景")
    parameters: dict = Field(description="模型提供的函数参数 JSON Schema")
    strict: bool | None = Field(None, description="是否要求模型严格遵循参数结构")

    @field_validator("parameters")
    @classmethod
    def object_schema(cls, value):
        if value.get("type") != "object" or not isinstance(
            value.get("properties"), dict
        ):
            raise ValueError("工具参数必须是包含 properties 的对象 Schema")
        return value


class ToolSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["function"] = Field("function", description="工具协议类型")
    function: FunctionDefinition = Field(description="模型可调用的函数定义")
