from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from ...llm.protocol import FunctionDefinition, ToolSchema
from .context import Correction


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    title: str | Callable
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable
    read_only: bool
    parallel: bool
    model_arg: str | None
    argument_limit: int
    summary: Callable[[BaseModel], dict] | None = None

    def parse(self, raw):
        model = self.input_model.model_validate(raw)
        return model.model_dump(mode="json", exclude_unset=True)

    async def invoke(self, ctx, args):
        # 审计和消息回填使用 JSON，调用函数时还原嵌套模型。
        model = self.input_model.model_validate(args)
        kwargs = {self.model_arg: model} if self.model_arg else dict(model)
        result = await self.handler(ctx, **kwargs)
        if isinstance(result, Correction):
            return result
        # 只接受已声明的返回结构，避免把子类附加字段写入工具消息。
        if isinstance(result, BaseModel):
            result = result.model_dump()
        return self.output_model.model_validate(result, strict=True)

    def schema(self):
        return ToolSchema(
            function=FunctionDefinition(
                name=self.name,
                description=self.description,
                parameters=self.input_model.model_json_schema(),
            )
        ).model_dump(exclude_none=True)
