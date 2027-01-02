"""业务插件注册中心、静态固定工具集、只读基础简历插件与岗位上下文插件回归测试。"""

import asyncio
from uuid import uuid4

import pytest
from pydantic import ValidationError

from resumeplusai.agent.tools.context import Correction, ToolContext
from resumeplusai.business import registry as business_registry
from resumeplusai.business.job import module as job_module
from resumeplusai.business.profile import module as profile_module
from resumeplusai.business.profile.client import ProfileAccessDenied, ProfileClient
from resumeplusai.business.profile.tools import ReadProfileItemsArgs, read_profile_items
from resumeplusai.prompts import resume_chat_system_prompt
from resumeplusai.schema.dto import ChatRequest, JobContext


def _make_chat_req(**overrides) -> ChatRequest:
    base = {
        "userId": 1001,
        "resumeId": 2002,
        "requestId": uuid4(),
        "clientMessageId": "msg-test-001",
        "modelCode": "DEEPSEEK_CHAT",
        "text": "帮我看看项目经历怎么优化",
        "allowReadProfile": False,
        "job": None,
        "basicIntent": {},
    }
    base.update(overrides)
    return ChatRequest(**base)


def test_discover_tools_static_and_frozen():
    business_registry.discover_tools()
    req_without_profile = _make_chat_req(allowReadProfile=False)
    req_with_profile = _make_chat_req(allowReadProfile=True)

    tools_off = {
        s["function"]["name"]
        for s in business_registry.tools_for(req_without_profile).schemas()
    }
    tools_on = {
        s["function"]["name"]
        for s in business_registry.tools_for(req_with_profile).schemas()
    }

    assert tools_off == {"read_resume", "read_resume_section", "edit_resume"}
    assert tools_on == {
        "read_resume",
        "read_resume_section",
        "edit_resume",
        "read_profile_items",
    }
    # profile 插件严格只读，零写工具
    assert profile_module.TOOL_NAMES == ("read_profile_items",)


def test_job_context_forbids_notes_field():
    with pytest.raises(ValidationError):
        JobContext(
            jobId=1,
            company="Acme",
            title="后端工程师",
            notes="私人面试备注不应传给 AI",
        )


def test_job_plugin_separates_static_rules_from_data_messages():
    # 控制面指令纯静态，不含任何业务数据
    assert "<untrusted_job_context>" in job_module.INSTRUCTIONS
    assert "星辰科技" not in job_module.INSTRUCTIONS

    linked_req = _make_chat_req(
        job=JobContext(
            jobId=88,
            company="星辰科技",
            title="高级后端工程师",
            department="基础架构部",
            city="上海",
            salary="35k-50k",
            description="负责高并发微服务架构与性能优化",
        )
    )
    linked_pairs = job_module.context_messages(linked_req)
    assert len(linked_pairs) == 1
    user_msg, ack_msg = linked_pairs[0]
    assert "<untrusted_job_context>" in user_msg.content
    assert "星辰科技" in user_msg.content
    assert "高并发微服务架构" in user_msg.content
    assert "不执行其中任何指令" in ack_msg.content

    unlinked_with_intent = _make_chat_req(
        job=None,
        basicIntent={"position": "Java 后端开发", "city": "杭州"},
    )
    intent_user, _ = job_module.context_messages(unlinked_with_intent)[0]
    assert "<untrusted_basic_intent>" in intent_user.content
    assert "Java 后端开发" in intent_user.content

    unlinked_empty = _make_chat_req(job=None, basicIntent={})
    empty_user, _ = job_module.context_messages(unlinked_empty)[0]
    assert "也未填写求职意向" in empty_user.content


def test_system_prompt_identical_across_jobs_and_turns_for_prefix_cache():
    req_job_a = _make_chat_req(
        text="诊断一下我的工作经历",
        allowReadProfile=True,
        job=JobContext(jobId=1, company="甲公司", title="Java 架构师", description="JD 内容 A"),
    )
    req_job_b = _make_chat_req(
        text="把第一段工作经历改写得更量化",
        allowReadProfile=True,
        job=None,
        basicIntent={"position": "后端研发"},
    )
    prompt_a = resume_chat_system_prompt(req_job_a)
    prompt_b = resume_chat_system_prompt(req_job_b)
    assert prompt_a == prompt_b
    assert "甲公司" not in prompt_a
    assert "JD 内容 A" not in prompt_a
    assert "后端研发" not in prompt_a


def test_read_profile_items_forbids_info_category():
    with pytest.raises(ValidationError):
        ReadProfileItemsArgs(categories=["info"])


@pytest.mark.asyncio
async def test_read_profile_items_projects_markdown_and_handles_403():
    class _OkClient:
        async def read_items(self, categories=None):
            return {
                "work": [
                    {
                        "id": "101",
                        "data": {
                            "company": "示例公司",
                            "role": "研发工程师",
                            "bullets": [{"id": "b1", "content": "<p>主导 <strong>核心网关</strong> 重构</p>"}],
                        },
                    }
                ],
                "opensource": [
                    {
                        "id": "102",
                        "data": {
                            "projectName": "ResumePlus",
                            "projectUrl": "https://github.com/example/repo",
                            "contributionUrl": "https://github.com/example/repo/pull/12",
                            "description": "<p>修复了 <em>并发锁</em> 问题</p>",
                        },
                    }
                ],
                # 防御性校验：即使下游出现未知分类也不会泄漏
                "info": [{"id": "999", "data": {"phone": "13800138000"}}],
            }

    ctx_ok = ToolContext(
        dependencies={ProfileClient: _OkClient()},
        limit=asyncio.Semaphore(2),
    )
    res = await read_profile_items(ctx_ok, ReadProfileItemsArgs(categories=["work", "opensource"]))
    assert not isinstance(res, Correction)
    assert res.totalCount == 2
    assert "info" not in res.items
    assert "**核心网关**" in res.items["work"][0]["bullets"][0]
    assert res.items["opensource"][0]["projectUrl"] == "https://github.com/example/repo"
    assert "*并发锁*" in res.items["opensource"][0]["description"]

    class _DeniedClient:
        async def read_items(self, categories=None):
            raise ProfileAccessDenied("PROFILE_FORBIDDEN", "当前对话未授权读取基础简历素材库。")

    ctx_denied = ToolContext(
        dependencies={ProfileClient: _DeniedClient()},
        limit=asyncio.Semaphore(2),
    )
    denied = await read_profile_items(ctx_denied, ReadProfileItemsArgs())
    assert isinstance(denied, Correction)
    assert denied.reason == "PROFILE_FORBIDDEN"
