"""Opt-in paid provider check. Synthetic content only, no database or Java service."""

import asyncio
import os
from dataclasses import replace

import pytest

from resumeplusai.business.resume import client as resume
from resumeplusai.business.resume.workspace import ResumeWorkspace
from resumeplusai.core.settings import settings
from resumeplusai.service.model_service import get_config


@pytest.mark.skipif(
    os.getenv("AI_TEST_LIVE") != "1", reason="requires paid provider access"
)
@pytest.mark.parametrize("code", ["DS_V41_FLASH", "QWEN38_FLASH", "GLM53_FLASH"])
@pytest.mark.asyncio
async def test_live(code, monkeypatch, make_runner):
    cfg = get_config(code, settings)
    assert cfg.url.rstrip("/") in {
        "https://api.deepseek.com",
        "https://api.deepseek.com/beta",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://open.bigmodel.cn/api/paas/v4",
    }
    if cfg.provider == "DEEPSEEK" and os.getenv("AI_TEST_STRICT") == "1":
        cfg = replace(cfg, url="https://api.deepseek.com/beta")
    a = make_runner(
        replace(cfg, output=min(cfg.output, 2048)),
        "第一个项目写得太乱了，直接帮我整理成三条重点。",
    )
    patches = []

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
        return {"suggestionCount": 1, "sections": rows}

    monkeypatch.setattr(resume, "request", backend)
    async with asyncio.timeout(150):
        await a.run()
    assert (
        a.tools.context.require(ResumeWorkspace).suggestion_count
        and len(a.state.model_calls) >= 3
        and patches
    )
    item = patches[-1]["sections"][0]["entries"][0]
    assert item["source"] == 1 and item["fields"]
    fields = item["fields"]
    assert (
        len(fields.get("highlights", [])) == 3
        or fields.get("description", "").count("<li>") == 3
        or fields.get("description", "").count("<p>") == 3
    )
    print(code, len(a.state.model_calls), [t.request.name for t in a.state.tool_calls])
