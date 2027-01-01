"""按请求开始时的公开定价目录计算单次实时推理成本，不用本地上下文估算补齐用量。"""

import logging
from datetime import timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, localcontext

from .catalog import PricingSnapshot, load_catalog, match_official_pricing

BEIJING = timezone(timedelta(hours=8), "Asia/Shanghai")
SCALE = Decimal("0.0000000001")


def resolve_time_period(catalog, local):
    if local.weekday() >= 5 or not any(a <= local.time() < b for a, b in catalog.peak):
        return "OFF_PEAK"
    spans = catalog.holidays.get(local.year)
    if spans is None:
        return None
    day = local.strftime("%m-%d")
    return "OFF_PEAK" if any(s[:5] <= day <= s[-5:] for s in spans) else "PEAK"


def resolve_price_tier(model, count):
    for index, tier in enumerate(model.tiers, 1):
        if tier.up_to is None or count <= tier.up_to:
            return index, tier
    return None, None


def calculate_cost(config, result, started):
    catalog = load_catalog()
    model, channel, official = match_official_pricing(
        config.code, config.url, config.model
    )
    local = started.astimezone(BEIJING)
    currency = (channel.currency or catalog.currency) if (channel and official) else None
    base = dict(
        modelCode=config.code,
        modelId=config.model,
        modelVersion=(model.version if model else None) or config.model,
        responseModel=result.metadata.response_model,
        provider=config.provider,
        channel="official" if official else "custom",
        region=channel.region if (channel and official) else "unknown",
        protocol=config.protocol,
        currency=currency,
        unit=catalog.unit,
        timezone=catalog.timezone,
        calledAt=local,
        effectiveFrom=catalog.effective_from,
        pricingVersion=catalog.version,
        source=model.source if model else None,
    )

    def unknown(reason):
        return PricingSnapshot(**base, reason=reason)

    if (
        model is None
        or channel is None
        or not official
        or started < catalog.effective_from
        or not model.tiers
    ):
        return unknown("PRICE_UNAVAILABLE")
    usage = result.metadata.usage
    if not usage or usage.input_tokens is None:
        return unknown("USAGE_INCOMPLETE")
    index, tier = resolve_price_tier(model, usage.input_tokens)
    if not tier:
        return unknown("PRICE_UNAVAILABLE")
    period = "STANDARD" if tier.standard else resolve_time_period(catalog, local)
    if not period:
        return unknown("CALENDAR_UNAVAILABLE")
    rule = getattr(tier, period.lower())
    prices = dict(
        input=rule.input,
        cacheRead=rule.cache_read,
        cacheWrite=rule.cache_write,
        output=rule.output,
    )
    base.update(tier=index, upTo=tier.up_to, period=period, prices=prices)
    details = usage.input_token_details or {}
    read, write = details.get("cache_read"), details.get("cache_creation")
    # 当前实时调用不创建显式缓存。配置独立写入价后必须有写入证据。
    if (
        usage.output_tokens is None
        or (read is None and rule.cache_read is not None)
        or (write is None and rule.cache_write is not None)
    ):
        return unknown("USAGE_INCOMPLETE")
    miss = result.metadata.raw_usage.get("prompt_cache_miss_tokens")
    if miss is not None and read is not None and miss + read != usage.input_tokens:
        return unknown("USAGE_CONFLICT")
    normal = usage.input_tokens - (read or 0) - (write or 0)
    counts = dict(
        input=normal, cacheRead=read, cacheWrite=write, output=usage.output_tokens
    )
    if (
        any(n is not None and n < 0 for n in counts.values())
        or (
            usage.total_tokens is not None
            and usage.total_tokens != usage.input_tokens + usage.output_tokens
        )
        or not 0
        <= ((usage.output_token_details or {}).get("reasoning") or 0)
        <= usage.output_tokens
    ):
        return unknown("USAGE_CONFLICT")
    if any(n and prices[k] is None for k, n in counts.items()):
        return unknown("PRICE_UNAVAILABLE")
    with localcontext() as ctx:
        ctx.prec = 48
        amounts = {
            k: prices[k] * n / catalog.unit
            for k, n in counts.items()
            if n is not None and prices[k] is not None
        }
        total = sum(amounts.values()).quantize(SCALE, rounding=ROUND_HALF_UP)
        if total >= Decimal("10000000000"):
            return unknown("COST_OUT_OF_RANGE")
        amounts["total"] = total
    return PricingSnapshot(**base, quantities=counts, amounts=amounts)


def apply_pricing(config, result, started):
    # 计价失败不得中断回答，也不得遗留上一次部分用量算出的金额。
    result.estimated_cost = None
    try:
        snapshot = calculate_cost(config, result, started)
        result.pricing_snapshot = snapshot.model_dump(mode="json", exclude_none=True)
        total = snapshot.amounts.get("total")
        if result.actual_cost is None:
            result.currency = (
                snapshot.currency
                if snapshot.channel == "official" and total is not None
                else None
            )
        result.estimated_cost = total
    except Exception as exc:
        result.pricing_snapshot = {"reason": "PRICING_ERROR"}
        logging.warning(
            "pricing unavailable model=%s type=%s", config.code, type(exc).__name__
        )


def summarize_costs(messages):
    # 个人设置全局统计在 Java 端按 ai_model_call JOIN ai_run 聚合，此处仅用于单会话详情展示。
    totals, unknown = {}, 0
    for m in messages:
        if m.role != "assistant":
            continue
        amount = m.actual_cost if m.actual_cost is not None else m.estimated_cost
        if amount is None or not m.currency:
            unknown += 1
        else:
            totals[m.currency] = totals.get(m.currency, Decimal(0)) + amount
    return {
        "totals": {k: format(v, "f") for k, v in totals.items()},
        "unknown": unknown,
    }
