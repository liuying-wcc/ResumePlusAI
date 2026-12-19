"""与消息检查点使用同一个已锁定执行的事务。"""
import json
from sqlalchemy import text
from ..database.base import now
from ..schemas.message import MessageCost

def packed(value):
    return json.dumps(value, ensure_ascii=False, default=str) if value is not None else None


def usage_of(result):
    usage = result.metadata.usage
    inputs = usage.input_token_details or {} if usage else {}
    outputs = usage.output_token_details or {} if usage else {}
    return dict(input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                cache_read_tokens=inputs.get("cache_read"), cache_write_tokens=inputs.get("cache_creation"),
                reasoning_tokens=outputs.get("reasoning"))


def totals(values):
    return None if None in values else sum(values)


async def upsert(db, table, row):
    columns = ",".join(row)
    binds = ",".join(":"+k for k in row)
    changes = ",".join(f"{k}=:{k}" for k in row if k not in ("call_id","tool_call_id","started_at"))
    await db.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({binds}) ON DUPLICATE KEY UPDATE {changes}"), row)


async def persist(db, message, result):
    if not result.calls:
        return
    base = dict(chat_run_id=message.chat_run_id, assistant_message_id=message.id)
    models, tools, costs = [], [], []
    for call in result.calls:
        item = call["result"]
        usage = usage_of(item)
        costs.append(item)
        cost = MessageCost(estimatedCost=item.estimated_cost, actualCost=item.actual_cost,
                           currency=item.currency, pricingSnapshot=item.pricing_snapshot)
        models.append(dict(callNo=call["call_no"], textLength=item.length,
                           thinkingLength=len(item.thinking_content or ""),
                           thinkingDurationMs=item.thinking_duration_ms, status=call["status"], usage=usage,
                           cost=cost.model_dump(mode="json")))
        await upsert(db, "ai_model_call", dict(**base, **usage,
            **{k:v for k,v in call.items() if k not in ("result","refs","requests","final_only")},
            provider=message.provider, model=message.model, model_code=message.request_params["modelCode"],
            provider_request_id=item.metadata.provider_request_id, finish_reason=item.metadata.finish_reason,
            estimated_cost=item.estimated_cost, actual_cost=item.actual_cost, currency=item.currency,
            pricing_snapshot=packed(item.pricing_snapshot),
            detail=packed(dict(finalOnly=call.get("final_only",False), thinkingContent=item.thinking_content, thinkingDurationMs=item.thinking_duration_ms,
                               inputs=[*message.input_message_ids,*call["refs"]], requests=call["requests"],
                               metadata=item.metadata.snapshot(), params=message.request_params))))
    for tool in result.tools:
        tools.append(dict(tool["result_summary"]))
        await upsert(db, "ai_tool_call", dict(**base, **{
            k:packed(v) if k in ("arguments","result","result_summary") else v for k,v in tool.items()}))
    if len(models)>1:
        for key in models[0]["usage"]:
            setattr(message,key,totals([m["usage"][key] for m in models]))
        message.actual_cost = totals([c.actual_cost for c in costs])
        message.estimated_cost = totals([c.estimated_cost for c in costs])
        message.pricing_snapshot = None
    last = models[-1]["usage"]
    message.details = {**message.details, "modelCalls":models, "tools":tools, "contextUsage":last,
                       "usage":{"total_tokens":totals([message.input_tokens,message.output_tokens])}}


async def close_pending(db, run_id, state):
    for table in ("ai_tool_call","ai_model_call"):
        await db.execute(text(f"UPDATE {table} SET status=:state,finished_at=:ts WHERE chat_run_id=:rid AND status='RUNNING'"),
                         dict(state=state,ts=now(),rid=run_id))
