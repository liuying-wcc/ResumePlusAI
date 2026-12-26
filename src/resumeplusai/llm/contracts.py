"""单次模型请求的输出，业务工作副本不进入模型协议。"""

from dataclasses import dataclass, field
from decimal import Decimal
from io import StringIO

from ..core.contracts import ModelMetadata


@dataclass
class ModelOutput:
    metadata: ModelMetadata = field(default_factory=ModelMetadata)
    # 由计价模块提供。None 表示未知，不能用零替代。
    estimated_cost: Decimal | None = None
    actual_cost: Decimal | None = None
    currency: str | None = None
    pricing_snapshot: dict | None = None
    # 只接收适配器明确标记为可展示的内容，不从原始响应推断。
    thinking_content: str | None = None
    thinking_duration_ms: int | None = None
    _text: StringIO = field(default_factory=StringIO, repr=False)

    def append(self, delta: str) -> None:
        self._text.write(delta)

    @property
    def content(self) -> str:
        return self._text.getvalue()

    @property
    def length(self) -> int:
        return self._text.tell()
