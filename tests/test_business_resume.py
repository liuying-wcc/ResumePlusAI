import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from resumeplusai.agent.tools.context import Correction, ToolContext
from resumeplusai.business.registry import (
    build_dependencies,
    final_reminder,
    instructions,
    tools_for,
)
from resumeplusai.business.resume.module import INSTRUCTIONS, TOOL_NAMES
from resumeplusai.business.resume.workspace import ResumeWorkspace


def request():
    return SimpleNamespace(userId=101, resumeId=202, requestId=uuid4())


def test_missing_identity_does_not_expose_resume_tools_or_dependencies():
    req = request()
    req.userId = 0
    names = {item["function"]["name"] for item in tools_for(req).schemas()}
    assert names.isdisjoint(TOOL_NAMES)
    assert ResumeWorkspace not in build_dependencies(req)
    assert INSTRUCTIONS not in instructions(req)
    assert "修改建议" not in final_reminder(req, build_dependencies(request()))


@pytest.mark.asyncio
async def test_workspace_is_per_turn_and_uses_verified_java_input(monkeypatch):
    req = request()
    tools = tools_for(req)
    services = build_dependencies(req)
    workspace = services[ResumeWorkspace]
    assert INSTRUCTIONS in instructions(req)
    assert "修改建议" in final_reminder(req, services)
    other_turn = build_dependencies(request())[ResumeWorkspace]
    ctx = ToolContext(services, asyncio.Semaphore(3))
    expected = {
        "userId": "101",
        "resumeId": "202",
        "requestId": str(req.requestId),
    }

    def row(name):
        return {
            "contentId": "44",
            "type": "PROJECT",
            "data": {"items": [{"name": name}]},
        }

    async def java(method, path, *, json):
        assert method == "POST"
        if path == "/internal/ai/tools/read-resume":
            await asyncio.sleep(0)
            assert json == expected
            result = {"code": 200, "data": {"sections": [row("initial")]}}
        else:
            assert path == "/internal/ai/tools/submit-resume-patch"
            assert json["query"] == expected
            value = json["patch"]["sections"][0]["entries"][0]["fields"]["name"]
            if value == "invalid":
                result = {"code": 422, "message": "INVALID_ENTRY"}
            else:
                result = {
                    "code": 200,
                    "data": {
                        "sections": [row(value)],
                        "suggestionCount": 1,
                    },
                }
        return httpx.Response(200, json=result, request=httpx.Request(method, path))

    backend = AsyncMock(side_effect=java)
    monkeypatch.setattr(httpx.AsyncClient, "request", backend)
    full = tools.get("read_resume")
    section = tools.get("read_resume_section")
    first, second = await asyncio.gather(
        full.invoke(ctx, {}), section.invoke(ctx, {"sectionType": "PROJECT"})
    )
    assert first == second and backend.await_count == 1

    async def edit(name):
        change = {
            "operation": "update_project",
            "target": "project_1",
            "data": {"name": name},
        }
        return await tools.get("edit_resume").invoke(ctx, {"changes": [change]})

    changed = await edit("updated")
    assert changed.suggestionCount and "private" not in changed.model_dump_json()
    rejected = await edit("invalid")
    assert isinstance(rejected, Correction) and rejected.reason == "INVALID_ENTRY"
    latest = await full.invoke(ctx, {})
    assert latest.sections[0].items[0].name == "updated"
    assert backend.await_count == 3
    assert workspace.suggestion_count
    assert not hasattr(workspace, "original_document")
    assert "未生成修改建议" not in final_reminder(req, services)
    assert other_turn.snapshot is None and not other_turn.suggestion_count
