from datetime import date, datetime, time
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)

Price = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PricingRule(Rule):
    input: Price
    cache_read: Price | None = None
    cache_write: Price | None = None
    output: Price


class PricingTier(Rule):
    up_to: PositiveInt | None = None
    standard: PricingRule | None = None
    peak: PricingRule | None = None
    off_peak: PricingRule | None = None

    @model_validator(mode="after")
    def check_periods(self):
        if (self.peak is None) != (self.off_peak is None) or bool(
            self.standard
        ) == bool(self.peak):
            raise ValueError("每档需配置标准价或完整的峰谷价格")
        return self


class Channel(Rule):
    base_url: str = Field(pattern=r"^https://[^?#@]+$")
    aliases: list[str] = []
    region: str
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    protocol: Literal["openai_chat"]

    def matches_url(self, url: str) -> bool:
        target = url.strip().rstrip("/").lower()
        candidates = (self.base_url, *self.aliases)
        return any(target == item.strip().rstrip("/").lower() for item in candidates)


class ModelPricing(Rule):
    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    name: str = Field(min_length=1)
    model_id: str = Field(min_length=1, max_length=128)
    version: str | None = None
    provider: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    enabled: bool
    context_limit: PositiveInt
    max_output_tokens: PositiveInt
    source: str
    tiers: list[PricingTier] = []

    @model_validator(mode="after")
    def check_limits(self):
        if self.max_output_tokens >= self.context_limit:
            raise ValueError("输出预算必须小于上下文容量")
        last = 0
        for tier in self.tiers:
            if last is None or tier.up_to is not None and tier.up_to <= last:
                raise ValueError("价格分档上界必须递增")
            last = tier.up_to
        return self


class Catalog(Rule):
    default_model: str
    version: str
    effective_from: AwareDatetime
    timezone: Literal["Asia/Shanghai"]
    unit: PositiveInt
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    peak: list[tuple[time, time]]
    holidays: dict[int, list[str]]
    providers: dict[str, Channel]
    models: list[ModelPricing]

    @model_validator(mode="after")
    def check_catalog(self):
        codes = {m.code for m in self.models}
        if len(codes) != len(self.models) or self.default_model not in codes:
            raise ValueError("模型编码重复或默认模型不存在")
        if any(m.provider not in self.providers for m in self.models):
            raise ValueError("供应商未配置")
        last = time.min
        for start, end in self.peak:
            if start < last or start >= end:
                raise ValueError("高峰时段无效")
            last = end
        for year, ranges in self.holidays.items():
            for span in ranges:
                start, end = [
                    date.fromisoformat(f"{year}-{x}") for x in span.split("/")
                ]
                if start > end:
                    raise ValueError("节假日区间无效")
        return self


class PricingSnapshot(Rule):
    modelCode: str
    modelId: str
    modelVersion: str
    responseModel: str | None = None
    provider: str
    channel: str
    region: str
    protocol: str
    currency: str | None = None
    unit: int
    timezone: str
    calledAt: datetime
    effectiveFrom: datetime
    pricingVersion: str
    source: str | None = None
    period: str | None = None
    tier: int | None = None
    upTo: int | None = None
    prices: dict[str, Decimal | None] = {}
    quantities: dict[str, int | None] = {}
    amounts: dict[str, Decimal] = {}
    reason: str | None = None


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    path = Path(__file__).resolve().parents[1] / "config" / "model_pricing.yaml"
    return Catalog.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def get_model(code: str) -> ModelPricing | None:
    return next((m for m in load_catalog().models if m.code == code), None)


def match_official_pricing(
    code: str, base_url: str, model_id: str
) -> tuple[ModelPricing | None, Channel | None, bool]:
    """按 code 或 (官方接口地址, model_id) 匹配公开单价；非官方地址返回 official=False。"""
    catalog = load_catalog()
    by_code = get_model(code)
    if by_code is not None:
        channel = catalog.providers[by_code.provider]
        if channel.matches_url(base_url) and by_code.model_id == model_id:
            return by_code, channel, True
    for entry in catalog.models:
        if entry.model_id != model_id:
            continue
        channel = catalog.providers[entry.provider]
        if channel.matches_url(base_url):
            return entry, channel, True
    if by_code is not None:
        return by_code, catalog.providers[by_code.provider], False
    return None, None, False


def display_name(model_id: str) -> str:
    return next(
        (m.name for m in load_catalog().models if m.model_id == model_id), model_id
    )
