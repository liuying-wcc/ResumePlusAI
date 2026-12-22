"""Opt-in paid provider check. Synthetic content only, no database or Java service."""

import asyncio
import os
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from resumeplusai.agent.executor import ModelExecutor
from resumeplusai.agent.ledger import Checkpoints
from resumeplusai.agent.tools.handlers import resume
from resumeplusai.core.settings import settings
from resumeplusai.service.model_service import get_config
from resumeplusai.service.streaming import StreamWriter


@pytest.mark.skipif(
    os.getenv("AI_TEST_LIVE") != "1", reason="requires paid provider access"
)
@pytest.mark.parametrize("code", ["DS_V41_FLASH", "QWEN38_FLASH", "GLM53_FLASH"])
@pytest.mark.asyncio
async def test_live(code, monkeypatch):
    cfg = get_config(code, settings)
    assert cfg.url.rstrip("/") in {
        "https://api.deepseek.com",
        "https://api.deepseek.com/beta",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://open.bigmodel.cn/api/paas/v4",
    }
    if cfg.provider == "DEEPSEEK" and os.getenv("AI_TEST_STRICT") == "1":
        cfg = replace(cfg, url="https://api.deepseek.com/beta")
    a = ModelExecutor(
        replace(cfg, output=min(cfg.output, 2048)),
        "第一个项目写得太乱了，直接帮我整理成三条重点。",
    )
    a.req = SimpleNamespace(
        userId=1, resumeId=1, requestId=uuid4(), versionId=None, baseHash="a" * 64
    )
    a.feed = StreamWriter().feed
    a.initial_id = "synthetic"
    a.message_id = 1
    patches = []

    async def save(_):
        pass

    async def backend(client, method, path, **kwargs):
        if path == "tools/read-resume":
            return {
                "sections": [
                    {
                        "contentId": "8123",
                        "type": "PROJECT",
                        "data": {
                            "items": [
                                {
                                    "name": "图书借阅系统",
                                    "role": "开发",
                                    "description": "<p>维护借还接口，设计库存表，还负责导入图书数据和测试，整理了接口文档。</p>",
                                }
                            ]
                        },
                    }
                ]
            }
        assert path == "tools/submit-resume-patch"
        patches.append(kwargs["json"]["patch"])
        fields = patches[-1]["sections"][0]["entries"][0]["fields"]
        rows = (await backend(client, method, "tools/read-resume"))["sections"]
        rows[0]["data"]["items"][0].update(fields)
        return {"document": {"content": []}, "sections": rows}

    a.checkpoint = Checkpoints(a.result, save)
    monkeypatch.setattr(resume, "request", backend)
    async with asyncio.timeout(150):
        async for _ in a.stream():
            pass
    assert a.result.candidate and len(a.result.calls) >= 3 and patches
    item = patches[-1]["sections"][0]["entries"][0]
    assert item["source"] == 1 and item["fields"]
    fields = item["fields"]
    assert (
        len(fields.get("highlights", [])) == 3
        or fields.get("description", "").count("<li>") == 3
        or fields.get("description", "").count("<p>") == 3
    )
    print(code, len(a.result.calls), [t["tool_name"] for t in a.result.tools])
