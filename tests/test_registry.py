import json
from types import SimpleNamespace
from typing import Annotated
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field, ValidationError

from resumeplusai.agent.tools import batch
from resumeplusai.agent.tools import registry as api
from resumeplusai.agent.tools.context import ToolContext, ToolState
from resumeplusai.agent.tools.registry import (
    ToolRegistry,
    discover_tools,
    parse_calls,
    registry,
)
from resumeplusai.core.contracts import ChatError


class Entry(BaseModel):
    value: int = Field(description="查询结果值")


@pytest.mark.asyncio
async def test_decorator_injection_defaults_and_non_cached_dispatch(monkeypatch):
    local = ToolRegistry()
    calls = []

    @local.tool(name="lookup", title="查询", parallel=True)
    async def lookup_entry(
        ctx: ToolContext,
        entry: Entry,
        count: Annotated[int, Field(ge=1, description="数量")] = 2,
    ) -> Entry:
        """查询指定条目。"""
        calls.append(ctx.request)
        return {"value": entry.value * count}

    schema = local.schemas()[0]["function"]
    assert schema["description"] == "查询指定条目。"
    props = schema["parameters"]["properties"]
    assert set(props) == {"entry", "count"}
    assert props["count"]["description"] == "数量"
    assert props["count"]["default"] == 2
    assert schema["parameters"]["required"] == ["entry"]
    monkeypatch.setattr(api, "registry", local)
    monkeypatch.setattr(batch, "registry", local)
    state = ToolState(object(), SimpleNamespace(tools=[]), lambda *a, **kw: None)
    requests = parse_calls(
        {
            i: {"id": str(i), "name": "lookup", "args": '{"entry":{"value":3}}'}
            for i in range(2)
        }
    )
    outputs = await batch.execute_tools(
        state, {"call_no": 1, "call_id": "c", "requests": requests}, AsyncMock(), 16
    )
    assert calls == [state.req, state.req] and not state.cache
    assert [json.loads(o["content"])["data"] for o in outputs] == [{"value": 6}] * 2
    with pytest.raises(ValidationError):
        local.get("lookup").parse({"entry": {"value": 1}, "count": 0})


def test_duplicate_invalid_and_frozen():
    local = ToolRegistry()

    @local.tool
    async def ping(ctx: ToolContext) -> Entry:
        """Ping."""

    with pytest.raises(ValueError):
        local.tool(ping)
    with pytest.raises(TypeError):

        @local.tool
        async def invalid(ctx: ToolContext, x):
            """Missing type."""

    local.freeze()
    with pytest.raises(RuntimeError):
        local.tool(name="other")(ping)


def test_discovery_and_contract():
    discover_tools()
    discover_tools()
    schemas = {s["function"]["name"]: s["function"] for s in registry.schemas()}
    assert set(schemas) == {
        "read_resume",
        "read_resume_section",
        "edit_resume",
    }
    for schema in schemas.values():
        assert schema["parameters"]["additionalProperties"] is False
        assert "ctx" not in schema["parameters"]["properties"]
    section = registry.get("read_resume_section")
    assert section.parse({"sectionTitle": " 作品 "}) == {
        "sectionTitle": "作品",
        "sectionType": "CUSTOM",
    }
    assert registry.get("read_resume").cacheable
    edit = registry.get("edit_resume")
    assert not edit.parallel and not edit.cacheable
    assert edit.argument_limit == 65536
    schema = schemas["edit_resume"]["parameters"]
    assert set(schema["properties"]) == {"changes"}
    fields = schema["$defs"]["Project"]["properties"]
    assert set(fields) == {"name", "role", "description", "highlights"}
    assert all(f["description"] for f in fields.values())
    assert "args" not in schemas["read_resume_section"]["parameters"]["properties"]


@pytest.mark.parametrize(
    "name,args",
    [
        ("read_resume", {"userId": 1}),
        ("read_resume_section", {"itemIndex": 1}),
        ("read_resume_section", {"sectionType": "PROJECT", "itemIndex": "1"}),
        ("read_resume_section", {"contentId": "1", "ctx": {}}),
        ("read_resume_section", {"sectionTitle": "x", "sectionType": "WORK"}),
        ("prepare_resume_edit", {"scope": []}),
        ("submit_resume_patch", {"changes": [{"newValue": "x", "extra": True}]}),
        ("edit_resume", {"changes": []}),
        ("unknown", {}),
    ],
)
def test_bad_calls(name, args):
    discover_tools()
    request = parse_calls({0: {"name": name, "id": "a", "args": json.dumps(args)}})[0]
    assert request["error"]["code"] in ("UNKNOWN_TOOL", "INVALID_ARGUMENT")
    assert request["args"] == {}


def test_missing_or_duplicate_ids_fail_closed():
    discover_tools()
    for uid in ("", "a"):
        with pytest.raises(ChatError):
            parse_calls(
                {
                    0: {"name": "read_resume", "id": "a", "args": "{}"},
                    1: {"name": "read_resume", "id": uid, "args": "{}"},
                }
            )


def test_mixed_edit_batch_is_parsed_in_order():
    discover_tools()
    calls = parse_calls(
        {
            0: {"name": "read_resume", "id": "a", "args": "{}"},
            1: {
                "name": "edit_resume",
                "id": "b",
                "args": '{"changes":[{"operation":"add_skill","data":{"content":"Python"}}]}',
            },
        }
    )
    assert [r["id"] for r in calls] == ["a", "b"] and all(
        "error" not in r for r in calls
    )


def test_bad_arguments_are_redacted():
    discover_tools()
    for raw, code in [
        ('{"userId":"secret"', "INVALID_JSON"),
        (
            '{"changes":[{"operation":"update_project","target":"secret","data":{"highlights":"private"}}]}',
            "INVALID_ARGUMENT",
        ),
    ]:
        call = parse_calls({0: {"name": "edit_resume", "id": "a", "args": raw}})[0]
        assert call["error"]["code"] == code
        assert "secret" not in repr(call) and "private" not in repr(call)
    assert call["error"]["field"] == "changes[0].update_project.data.highlights"


@pytest.mark.parametrize("strict", [True, False])
def test_outbound_contract_and_descriptions(strict):
    from resumeplusai.llm.protocol import ToolSchema
    from resumeplusai.llm.schema_adapter import adapt_tools

    discover_tools()
    config = SimpleNamespace(
        provider="DEEPSEEK",
        model="deepseek-flash",
        url="https://api.deepseek.com/beta" if strict else "https://mock.invalid",
    )
    for tool in adapt_tools(config, registry.schemas()):
        assert set(tool) == {"type", "function"} and tool["type"] == "function"
        fn = tool["function"]
        assert set(fn) == {"name", "description", "parameters"} | (
            {"strict"} if strict else set()
        )
        assert fn.get("strict", False) is strict
        with pytest.raises(ValidationError):
            ToolSchema.model_validate(
                {**tool, "function": {**fn, "output_model": "private"}}
            )

        with pytest.raises(ValidationError):
            ToolSchema.model_validate(
                {**tool, "function": {**fn, "parameters": {"type": "array"}}}
            )

        def verify(node):
            if not isinstance(node, dict):
                return
            assert not {
                "const",
                "discriminator",
                "oneOf",
                "default",
                "title",
            }.intersection(node)
            if node.get("type") == "object":
                fields = node["properties"]
                assert all(
                    field.get("description", "").strip() for field in fields.values()
                )
                assert node["additionalProperties"] is False
                if strict:
                    assert set(node["required"]) == set(fields)
                for field in fields.values():
                    verify(field)
            for child in node.get("anyOf", []):
                verify(child)
            verify(node.get("items"))
            for child in node.get("$defs", {}).values():
                verify(child)

        verify(fn["parameters"])


@pytest.mark.asyncio
async def test_output_contract():
    local = ToolRegistry()
    with pytest.raises(TypeError):

        @local.tool
        async def untyped(ctx: ToolContext) -> dict:
            """缺少输出契约。"""
            return {}

    @local.tool
    async def broken(ctx: ToolContext) -> Entry:
        """错误数据测试。"""
        return {"value": "invalid"}

    with pytest.raises(ValidationError):
        await local.get("broken").invoke(None, {})
