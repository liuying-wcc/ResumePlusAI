import asyncio
import json
from time import monotonic
from typing import Literal
from uuid import uuid4

from langchain_core.messages import ToolMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..clients.java_client import create_client, request
from ..core.exceptions import ChatError
from ..database.base import now
from ..streaming.events import event


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sectionType: Literal["BASIC","EDU","WORK","PROJECT","SKILL","HONORS","CUSTOM"] | None = None
    contentId: str | None = Field(default=None, pattern=r"^[1-9][0-9]{0,18}$")
    sectionTitle: str | None = Field(default=None, max_length=30)
    itemIndex: int | None = Field(default=None, ge=1, le=2147483647)


MAX_TOOLS = 6
MAX_PARALLEL = 3
TOOL_TIMEOUT = 10


def normalize(raw):
    args = Section.model_validate(raw).model_dump(exclude_none=True)
    if "sectionTitle" in args:
        args["sectionTitle"] = args["sectionTitle"].strip()
        if not args["sectionTitle"] or args.setdefault("sectionType", "CUSTOM") != "CUSTOM":
            raise ValueError()
    if "sectionType" not in args and "contentId" not in args:
        raise ValueError()
    if args.get("sectionType") in ("BASIC", "HONORS", "CUSTOM"):
        if args.pop("itemIndex", 1) != 1:
            raise ValueError()
    return args


LABELS = dict(BASIC="求职意向", EDU="教育经历", WORK="工作经历", PROJECT="项目经历",
              SKILL="专业技能", HONORS="荣誉奖项", CUSTOM="自定义模块")
TOOLS = [
    dict(type="function", function=dict(name="read_resume",description="整体分析或同时分析多个模块时优先调用一次，返回完整材料，不再逐个读取",
         parameters=dict(type="object",properties={},additionalProperties=False))),
    dict(type="function", function=dict(name="read_resume_section",
         description="按类型、contentId 或自定义标题读取。指定自定义模块名时必传 sectionTitle。仅列表条目使用 itemIndex，从 1 起，BASIC、CUSTOM、HONORS 禁传序号",
         parameters=dict(type="object",properties=dict(
             sectionType=dict(type="string",enum=list(LABELS)),
             sectionTitle=dict(type="string",description="自定义模块原始标题，精确匹配"),
             contentId=dict(type="string"),itemIndex=dict(type="integer",minimum=1)),additionalProperties=False)))
]


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    contentId: str = Field(pattern=r"^[1-9][0-9]{0,18}$")
    itemIndex: int = Field(ge=0, le=10000, description="列表从1起，非列表填0")
    field: Literal["description", "content", "position", "name", "school", "company",
                   "role", "degree", "major", "studyType", "highlights", "startDate", "endDate", "items"]
    op: Literal["UPDATE", "ADD", "DELETE"]


class Values(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    oldValue: str | dict | list[str] | None
    newValue: str | dict | list[str] | None


def edit_tool(name, description, key, model):
    return dict(type="function", function=dict(name=name, description=description,
        parameters=dict(type="object", required=[key], additionalProperties=False,
                        properties={key: dict(type="array", minItems=1, maxItems=30,
                                              items=model.model_json_schema())})))


PREPARE = "prepare_resume_edit"
SUBMIT = "submit_resume_patch"
TOOLS.extend([
    edit_tool(PREPARE, "明确要求修改且已读取原文后，声明授权范围。项目亮点用highlights字符串数组，经历改description，技能、荣誉、自定义改content，意向改position。整条增删用items。", "scope", Target),
    edit_tool(SUBMIT, "按上次声明的顺序提交局部修改。更新用原文和新纯文本，原值为数组时逐项返回等长字符串数组，保留序号，不插入换行或空项；新增用null和完整条目对象；删除用完整原条目对象和null。", "changes", Values),
])


def edit_args(name, args):
    key, model = ("scope", Target) if name == PREPARE else ("changes", Values)
    if not isinstance(args, dict) or set(args) != {key} or not isinstance(args[key], list) or not 1 <= len(args[key]) <= 30:
        raise ValueError()
    return {key: [model.model_validate(item).model_dump() for item in args[key]]}


def parse_calls(parts):
    requests = []
    for index in sorted(parts):
        part = parts[index]
        try:
            args = json.loads(part["args"] or "{}")
            if part["name"] in (PREPARE, SUBMIT):
                if len(parts) != 1:
                    raise ValueError()
                args = edit_args(part["name"], args)
            elif part["name"] == "read_resume_section":
                args = normalize(args)
            elif part["name"] != "read_resume" or args != {}:
                raise ValueError()
            if not part["id"] or len(part["id"])>255 or any(t["id"]==part["id"] for t in requests):
                raise ValueError()
        except (ValueError, ValidationError):
            raise ChatError("TOOL_ARGUMENT","简历工具参数无效，请说明具体模块和条目") from None
        requests.append(dict(name=part["name"],args=args,id=part["id"],type="tool_call"))
    return requests


def cache_key(request):
    return request["name"] + json.dumps(request["args"], sort_keys=True)


def from_resume(material, args):
    """只从本轮已授权、已脱敏的完整结果中派生。找不到时不再发起读取。"""
    sections = []
    for row in material["sections"]:
        kind, data = row["type"], row["data"]
        if args.get("sectionType", kind) != kind or args.get("contentId", row["contentId"]) != row["contentId"]:
            continue
        if "sectionTitle" in args and str(data.get("title") or "").strip() != args["sectionTitle"]:
            continue
        index = args.get("itemIndex")
        if index is not None:
            items = data.get("items")
            if kind in ("BASIC", "CUSTOM", "HONORS") or (kind == "SKILL" and not items):
                if index != 1:
                    raise ValueError()
            elif not isinstance(items, list) or index > len(items):
                raise ValueError()
            else:
                row = {**row, "data": {**data, "items": [items[index-1]], "itemIndex": index}}
        sections.append(row)
    if not sections:
        raise ValueError()
    if len(sections)>1 and args.get("sectionType")=="CUSTOM":
        return dict(sections=[], needsSelection=True, choices=[
            dict(contentId=r["contentId"], title=r["data"].get("title","")) for r in sections])
    return dict(sections=sections)


def should_finalize(executor, requests):
    return (len(executor.result.tools) + len(requests) > MAX_TOOLS
            or all(cache_key(r) in executor.cache for r in requests))


async def execute_tools(executor, call, checkpoint):
    result, req = executor.result, executor.req
    requests = call["requests"]
    if len(result.tools)+len(requests)>MAX_TOOLS:
        raise ChatError("TOOL_LIMIT","本轮读取次数已达上限，请缩小问题范围")
    keys = [cache_key(r) for r in requests]
    if all(key in executor.cache for key in keys):
        raise ChatError("TOOL_LOOP","重复读取没有获得新内容，已结束本轮")
    tasks = {}
    limit = asyncio.Semaphore(MAX_PARALLEL)
    records = []
    for r in requests:
        args = r["args"]
        title = "读取当前简历" if not args else "读取" + LABELS.get(args.get("sectionType"),"简历模块")
        title = {PREPARE: "确认修改范围", SUBMIT: "校验简历修改"}.get(r["name"], title)
        uid = str(uuid4())
        summary = dict(callNo=call["call_no"],toolCallId=uid,title=title,status="RUNNING",order=len(result.tools)+1)
        record = dict(tool_call_id=uid,provider_tool_call_id=r["id"],model_call_id=call["call_id"],
                      tool_name=r["name"],tool_index=summary["order"],arguments=args,
                      result=None,result_summary=summary,status="RUNNING",started_at=now(),
                      finished_at=None,duration_ms=None,error_code=None)
        result.tools.append(record)
        records.append(record)
    await checkpoint()
    for rec in records:
        executor.feed.publish(event("tool_start",**rec["result_summary"]))

    async def fetch(client,r):
        query = dict(userId=str(req.userId), resumeId=str(req.resumeId), requestId=str(req.requestId),
                     versionId=req.versionId, baseHash=req.baseHash)
        if r["name"] == PREPARE:
            scope = r["args"]["scope"]
            sections = [section for data in executor.cache.values() for section in data["sections"]]
            for target in scope:
                if not any(section["contentId"] == target["contentId"] and
                           section["data"].get("itemIndex", target["itemIndex"]) == target["itemIndex"]
                           for section in sections):
                    raise ValueError()
            if getattr(executor, "scope", None):
                raise ValueError()
            executor.scope = scope
            return dict(sections=[], scope=scope, ready=True)
        if r["name"] == SUBMIT:
            scope = getattr(executor, "scope", None)
            values = r["args"]["changes"]
            if not scope or len(values) != len(scope) or result.candidate is not None:
                raise ValueError()
            changes = [dict(target=t, **v) for t, v in zip(scope, values)]
            async with asyncio.timeout(TOOL_TIMEOUT):
                response = await request(client, "POST", "tools/submit-resume-patch",
                                         json=dict(query=query, patch=dict(scope=scope, changes=changes)))
            # The full private document must never enter tool logs or model context.
            labels = {s["contentId"]: LABELS.get(s["type"], "简历")
                      for data in executor.cache.values() for s in data["sections"]}
            actions = {"ADD": "新增", "DELETE": "删除", "UPDATE": "修改"}
            summary = "、".join(dict.fromkeys(
                actions[t["op"]] + labels[t["contentId"]] +
                (f"第{t['itemIndex']}条" if t["itemIndex"] else "") for t in scope))
            result.original_document = response.get("original")
            result.candidate = dict(resume_id=req.resumeId, base_hash=req.baseHash,
                                    document_json=response["document"], summary=summary[:120])
            return dict(sections=[], validated=True)
        if r["name"] == "read_resume_section":
            full = executor.cache.get("read_resume{}")
            if full is None and "read_resume{}" in tasks:
                full = await tasks["read_resume{}"]
            if full is not None:
                return from_resume(full, r["args"])
        async with limit, asyncio.timeout(TOOL_TIMEOUT):
            data = await request(client,"POST","tools/"+r["name"].replace("_","-"),
                                 json=dict(**query, **r["args"]))
            if not isinstance(data.get("sections"),list):
                raise ValueError()
            return data

    async def one(rec,key):
        started = monotonic()
        try:
            data = executor.cache[key] if key in executor.cache else await tasks[key]
            executor.cache[key] = data
            if data.get("needsSelection"):
                rec["result_summary"]["title"] = "读取自定义模块目录"
            rec.update(status="SUCCEEDED",result=data)
            rec["result_summary"]["sections"] = len(data["sections"])
            return ToolMessage(content=json.dumps(data,ensure_ascii=False),tool_call_id=rec["provider_tool_call_id"])
        except asyncio.CancelledError:
            rec.update(status="CANCELLED",error_code="CANCELLED")
            raise
        except Exception as exc:
            status = "TIMED_OUT" if isinstance(exc,TimeoutError) else "FAILED"
            rec.update(status=status,error_code="TOOL_"+status)
            message = ("修改未通过校验，请核对原文和修改范围" if rec["tool_name"] in (PREPARE, SUBMIT)
                       else "简历读取失败，请检查模块或稍后重试")
            raise ChatError(rec["error_code"], message) from None
        finally:
            rec.update(duration_ms=round((monotonic()-started)*1000),finished_at=now())
            rec["result_summary"].update(status=rec["status"],durationMs=rec["duration_ms"])
            kind = {"SUCCEEDED":"tool_end","CANCELLED":"tool_cancelled"}.get(rec["status"],"tool_error")
            executor.feed.publish(event(kind,**rec["result_summary"]))

    async with create_client() as client:
        for key,r in zip(keys,requests):
            if key not in executor.cache and key not in tasks:
                tasks[key] = asyncio.create_task(fetch(client,r))
        observers = [asyncio.create_task(one(rec,key)) for rec,key in zip(records,keys)]
        try:
            values = await asyncio.gather(*observers,return_exceptions=True)
        finally:
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks.values(),return_exceptions=True)
    await checkpoint()
    for value in values:
        if isinstance(value,BaseException):
            raise value
    return values
