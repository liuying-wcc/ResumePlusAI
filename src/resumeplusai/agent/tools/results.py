from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    code: str = Field(description="工具拒绝请求的原因代码")
    suggestion: str = Field(description="修正请求的建议")
    field: str | None = Field(None, description="出错参数在请求中的路径")
    type: str | None = Field(None, description="参数校验错误类型")


class RejectedResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    success: Literal[False] = Field(False, description="本次请求未执行成功")
    retryable: Literal[True] = Field(True, description="可修正参数后重新调用")
    error: ToolError = Field(description="本次请求的拒绝原因及修正建议")
