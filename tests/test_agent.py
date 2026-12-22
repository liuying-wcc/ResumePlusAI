import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from resumeplusai.agent.executor import ModelExecutor, should_finalize
from resumeplusai.agent.ledger import Checkpoints
from resumeplusai.agent.tools.handlers import resume
from resumeplusai.app import create_app
from resumeplusai.core.contracts import ChatError
from resumeplusai.core.settings import settings
from resumeplusai.llm import client
from resumeplusai.llm.catalog import load_catalog
from resumeplusai.service.model_service import get_config
from resumeplusai.service.streaming import StreamWriter


def test_routes(monkeypatch):
    monkeypatch.setattr(settings, "internal_service_token", SecretStr("test"))
    monkeypatch.setattr(settings, "db_name", "")
    app = create_app()
    assert len(app.openapi()["paths"]) == 6
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "UP"
        assert c.get("/internal/ai/models").status_code == 403
        assert (
            c.get(
                "/internal/ai/models", headers={"X-AI-Service-Token": "test"}
            ).status_code
            == 200
        )


def tool(i, name="read_resume_section", args=None):
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": f"t{i}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(
                        args
                        if args is not None
                        else {"target": "project" if i == 1 else f"project_{i}"}
                    ),
                },
            }
        ]
    }


@pytest.fixture
def agent(monkeypatch):
    def build(provider="QWEN"):
        monkeypatch.setattr(settings, provider.lower() + "_api_key", SecretStr("fake"))
        monkeypatch.setattr(settings, provider.lower() + "_enabled", True)
        monkeypatch.setattr(
            settings, provider.lower() + "_base_url", "https://mock.invalid/v1"
        )
        code = next(
            m.code
            for m in load_catalog().models
            if m.provider == provider and m.enabled
        )
        a = ModelExecutor(get_config(code, settings), "hello")
        a.req = SimpleNamespace(
            userId=1, resumeId=1, requestId=uuid4(), versionId=None, baseHash="a" * 64
        )
        a.feed = StreamWriter().feed
        a.initial_id = "first"
        a.message_id = 1
        a.saved = []

        async def save(snapshot):
            a.saved.append(snapshot)

        a.checkpoint = Checkpoints(a.result, save)
        return a

    return build


async def consume(a):
    return [part async for part in a.stream()]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["QWEN", "GLM", "DEEPSEEK"])
async def test_sdk(agent, monkeypatch, provider):
    a = agent(provider)
    import httpx2

    requests = []

    async def fake(self, request, **kwargs):
        assert a.saved[-1].calls[-1]["status"] == "RUNNING"
        requests.append(json.loads(request.content))

        def frame(delta=None, reason=None):
            data = {
                "id": "resp",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "fixture",
                "choices": [],
            }
            if delta is not None:
                data["choices"] = [
                    {"index": 0, "delta": delta, "finish_reason": reason}
                ]
            else:
                data["usage"] = {
                    "prompt_tokens": 21,
                    "completion_tokens": 8,
                    "total_tokens": 29,
                    "prompt_cache_hit_tokens": 12,
                    "prompt_cache_miss_tokens": 9,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                }
            return "data: " + json.dumps(data) + "\n\n"

        body = frame({"role": "assistant", "reasoning_content": "think"})
        if len(requests) == 1:
            body += (
                frame(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "a",
                                "type": "function",
                                "function": {"name": "read_resume", "arguments": "{"},
                            }
                        ]
                    }
                )
                + frame({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]})
                + frame({}, "tool_calls")
            )
        else:
            body += frame({"content": "hello"}) + frame({}, "stop")
        body += frame() + "data: [DONE]\n\n"
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream", "x-request-id": "req"},
            content=body,
            request=request,
        )

    monkeypatch.setattr(httpx2.AsyncClient, "send", fake)
    monkeypatch.setattr(resume, "request", AsyncMock(return_value={"sections": []}))
    await consume(a)
    assert len(requests) == 2
    assert {t["function"]["name"] for t in requests[0]["tools"]} == {
        "read_resume",
        "read_resume_section",
        "edit_resume",
    }
    assert "## 首先理解用户意图" in requests[0]["messages"][0]["content"]
    assert requests[1]["messages"][-2]["reasoning_content"] == "think"
    assert requests[1]["messages"][-1]["tool_call_id"] == "a"
    assert a.result.content == "hello" and a.result.thinking_content == "thinkthink"
    assert a.result.metadata.usage.input_token_details["cache_read"] == 12
    assert a.result.metadata.provider_request_id == "req"
    assert a.result.metadata.usage.output_token_details["reasoning"] == 3
    assert a.saved[0].calls[0]["status"] == "RUNNING"
    with pytest.raises(RuntimeError):
        await consume(a)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "limit",
        "last",
        "repeat",
        "edit",
        "repair",
        "rejected",
        "invalid",
        "incomplete",
        "stop",
        "oversize",
        "failed",
        "batch",
        "no_budget",
    ],
)
async def test_loop(monkeypatch, agent, case):
    a = agent()
    calls = []

    async def stream(sdk, config, messages, tools, meta):
        calls.append((list(messages), tools))
        i = len(calls)
        meta.finish_reason = "tool_calls"
        if case == "stop":
            raise asyncio.CancelledError
        if case == "invalid" and tools:
            yield tool(i, args={"userId": 1}), False
        elif case == "incomplete":
            meta.finish_reason = "length"
            yield {"content": "cut"}, False
        elif case == "oversize":
            yield tool(i, args={"contentId": "1" * 5000}), False
        elif case in ("no_budget", "batch") and i == 1:
            yield (
                {
                    "tool_calls": [
                        dict(
                            tool(j, args={"target": "project"})["tool_calls"][0],
                            index=j,
                        )
                        for j in range(17 if case == "no_budget" else 16)
                    ]
                },
                False,
            )
        elif i == {"edit": 3, "repair": 4, "rejected": 5}.get(case):
            assert tools
            meta.finish_reason = "stop"
            yield {"content": "done"}, False
        elif case in ("edit", "repair", "rejected") and i in (2, 3, 4) and tools:
            yield (
                tool(
                    i,
                    "edit_resume",
                    {
                        "changes": [
                            {
                                "operation": "update_project",
                                "target": "project_1",
                                "data": {"description": "b" if i == 2 else "corrected"},
                            }
                        ]
                    },
                ),
                False,
            )
        elif tools or case == "limit":
            yield tool(1 if case == "repeat" else i), False
        else:
            meta.finish_reason = "stop"
            yield {"content": "done"}, False

    monkeypatch.setattr(client, "stream", stream)
    java = AsyncMock(
        return_value={
            "sections": [
                {
                    "contentId": "1",
                    "type": "PROJECT",
                    "data": {"items": [{"description": "a"}]},
                }
            ],
            "original": {"content": "a"},
            "document": {"content": "b"},
        }
    )
    if case in ("repair", "rejected"):
        reject = {"rejected": "INVALID_ENTRY"}
        java.side_effect = [
            java.return_value,
            reject,
            reject if case == "rejected" else java.return_value,
            java.return_value,
        ]
    if case == "failed":
        java.side_effect = ValueError
    monkeypatch.setattr(resume, "request", java)
    errors = {
        "limit": "MODEL_LIMIT",
        "incomplete": "INCOMPLETE",
        "oversize": "TOOL_LIMIT",
        "failed": "TOOL_FAILED",
        "no_budget": "TOOL_LIMIT",
    }
    if case in errors:
        with pytest.raises(ChatError) as err:
            await consume(a)
        assert err.value.code == errors[case]
        assert len(calls) == {"limit": 10}.get(case, 1)
    elif case == "stop":
        with pytest.raises(asyncio.CancelledError):
            await consume(a)
        assert a.result.calls[-1]["status"] == "CANCELLED"
    else:
        await consume(a)
        assert bool(calls[-1][1]) == (case in ("edit", "repair", "rejected"))
        assert (
            len(calls)
            == {
                "repeat": 3,
                "edit": 3,
                "repair": 4,
                "last": 10,
                "batch": 2,
                "rejected": 5,
                "invalid": 10,
            }[case]
        )
        if case == "invalid":
            assert len(a.result.tools) == 9 and java.await_count == 0
            assert all(t["error_code"] == "INVALID_ARGUMENT" for t in a.result.tools)
        if case == "rejected":
            assert java.await_count == 4 and a.result.candidate
            assert [r["status"] for r in a.result.tools] == [
                "SUCCEEDED",
                "FAILED",
                "FAILED",
                "SUCCEEDED",
            ]
        if case == "repeat":
            assert len(calls[-1][0]) == 4
        if case == "batch":
            assert java.await_count == 1 and len(a.result.tools) == 16
        if case == "repair":
            assert a.result.candidate and java.await_count == 3
            assert "INVALID_ENTRY" in calls[2][0][-1]["content"]
            assert (
                java.await_args.kwargs["json"]["patch"]["sections"][0]["entries"][0][
                    "source"
                ]
                == 1
            )
            assert [r["status"] for r in a.result.tools][-2:] == ["FAILED", "SUCCEEDED"]
        if case == "edit":
            assert a.result.candidate and java.await_count == 2
            assert len(a.result.tools) == 2
            assert json.loads(calls[-1][0][-1]["content"])["data"]["applied"] is False
            patch = java.await_args.kwargs["json"]["patch"]
            assert patch["sections"][0]["entries"] == [
                {"source": 1, "fields": {"description": "<p>b</p>"}}
            ]
            read = json.loads(calls[1][0][-1]["content"])
            assert read["data"]["sections"][0]["items"][0]["ref"] == "project_1"
            assert "contentId" not in calls[1][0][-1]["content"]


@pytest.mark.asyncio
async def test_checkpoint_failure(agent, monkeypatch):
    a = agent()
    sdk = AsyncMock()
    monkeypatch.setattr(client, "stream", sdk)
    a.checkpoint.save = AsyncMock(side_effect=RuntimeError)
    with pytest.raises(RuntimeError):
        await consume(a)
    sdk.assert_not_called()


def test_budget():
    req = {"name": "read_resume", "args": {}}
    assert not should_finalize(15, [req], {})
    assert should_finalize(15, [req, req], {})


@pytest.mark.asyncio
async def test_recover_then_read_then_edit(agent, monkeypatch):
    a = agent()
    valid = {
        "operation": "update_project",
        "target": "project_1",
        "data": {"description": "一\\n二\\n三"},
    }
    calls = []

    async def stream(sdk, config, messages, tools, meta):
        calls.append(list(messages))
        i = len(calls)
        meta.finish_reason = "tool_calls"
        if i == 1:
            yield (
                tool(
                    i, "edit_resume", {"changes": [{**valid, "target": "project_99"}]}
                ),
                False,
            )
        elif i == 2:
            assert "INVALID_TARGET" in messages[-1]["content"]
            yield tool(i, "read_resume_section", {"sectionType": "PROJECT"}), False
        elif i == 3:
            yield tool(i, "edit_resume", {"changes": [valid]}), False
        elif i == 4:
            assert "INVALID_ENTRY" in messages[-1]["content"]
            yield (
                tool(i, "edit_resume", {"changes": [{**valid, "itemIndex": "1"}]}),
                False,
            )
        elif i == 5:
            assert "INVALID_ARGUMENT" in messages[-1]["content"]
            assert messages[-1]["tool_call_id"] == "t4"
            yield tool(i, "read_resume_section", {"sectionType": "PROJECT"}), False
        elif i == 6:
            yield tool(i, "edit_resume", {"changes": [valid]}), False
        else:
            assert tools
            meta.finish_reason = "stop"
            yield {"content": "完成"}, False

    java = AsyncMock(
        side_effect=[
            {
                "sections": [
                    {
                        "type": "PROJECT",
                        "contentId": "1",
                        "data": {"items": [{"description": "原文"}]},
                    }
                ]
            },
            {"rejected": "INVALID_ENTRY"},
            {
                "document": {"content": "ok"},
                "sections": [
                    {
                        "type": "PROJECT",
                        "contentId": "1",
                        "data": {"items": [{"description": "一\n二\n三"}]},
                    }
                ],
            },
        ]
    )
    monkeypatch.setattr(client, "stream", stream)
    monkeypatch.setattr(resume, "request", java)
    await consume(a)
    assert a.result.candidate and len(calls) == 7
    assert java.await_count == 3
    assert len(a.result.tools) == 6


@pytest.mark.asyncio
async def test_edit_read_edit_in_one_batch_and_revert(agent, monkeypatch):
    a = agent()
    patches = []

    def rows(name, role):
        return [
            {
                "contentId": "secret-id",
                "type": "PROJECT",
                "data": {"items": [{"name": name, "role": role}]},
            }
        ]

    async def backend(client, method, path, **kwargs):
        if path == "tools/read-resume":
            assert not patches
            return {"sections": rows("A", "开发")}
        patch = kwargs["json"]["patch"]
        patches.append(patch)
        fields = patch["sections"][0]["entries"][0]["fields"]
        if not fields:
            return {"unchanged": True}
        return {
            "original": {"private": "original"},
            "document": {"private": "candidate"},
            "sections": rows(fields.get("name", "A"), fields.get("role", "开发")),
        }

    def edit(**data):
        return "edit_resume", {
            "changes": [
                {"operation": "update_project", "target": "project_1", "data": data}
            ]
        }

    read = ("read_resume", {})
    actions = [
        (edit(name="B"), read, edit(role="测试"), read),
        (edit(name="A", role="开发"), read),
    ]

    async def stream(sdk, config, messages, tools, meta):
        assert tools
        results = [
            json.loads(m["content"])["data"] for m in messages if m["role"] == "tool"
        ]
        assert "secret-id" not in repr(messages) and "private" not in repr(messages)
        if results:
            assert results[1]["sections"][0]["items"][0]["name"] == "B"
            assert results[1]["sections"][0]["items"][0]["role"] == "开发"
            assert results[3]["sections"][0]["items"][0]["role"] == "测试"
            assert patches[1]["sections"][0]["entries"][0]["fields"] == {
                "role": "测试",
                "name": "B",
            }
            if len(results) == 4:
                assert a.result.candidate and a.result.original_document == {
                    "private": "original"
                }
            else:
                assert results[4]["unchanged"] is True
                assert results[5]["sections"][0]["items"][0]["name"] == "A"
        if actions:
            meta.finish_reason = "tool_calls"
            yield (
                {
                    "tool_calls": [
                        dict(
                            tool(len(results) + i, name, args)["tool_calls"][0], index=i
                        )
                        for i, (name, args) in enumerate(actions.pop(0))
                    ]
                },
                False,
            )
        else:
            meta.finish_reason = "stop"
            yield {"content": "完成"}, False

    monkeypatch.setattr(resume, "request", backend)
    monkeypatch.setattr(client, "stream", stream)
    await consume(a)
    assert (
        len(patches) == 3
        and a.result.candidate is None
        and a.result.original_document is None
    )
