"""前置语义意图路由、分步推荐 9 模块载荷与内部接口鉴权测试。"""

import json
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from resumeplusai.agent.messages import MessageHistory, SystemMessage, UserMessage
from resumeplusai.agent.runner import AgentResult, AgentRunner, RunContext
from resumeplusai.app import create_app
from resumeplusai.business.recommend.prompts import (
    build_context_pairs,
    build_system_prompt,
    build_task_prompt,
)
from resumeplusai.business.recommend.schemas import (
    OUTPUT_MODELS,
    BasicRecommendOutput,
    BulletDraft,
    EducationDraft,
    EducationRecommendOutput,
    ExperienceDraft,
    ExperienceRecommendOutput,
    OpensourceDraft,
    OpensourceRecommendOutput,
    ProjectDraft,
    ProjectRecommendOutput,
    RichItemDraft,
    RichListRecommendOutput,
    to_module_payload,
)
from resumeplusai.business.recommend.service import _execute_step
from resumeplusai.core.contracts import (
    ChatRunStatus,
    Execution,
    ModelConfig,
    StreamDelta,
)
from resumeplusai.core.settings import settings
from resumeplusai.schema.dto import (
    ConfirmedModule,
    JobContext,
    RecommendStepRequest,
)
from resumeplusai.service.intent_router import (
    IntentDecision,
    classify_intent,
    turn_guidance,
)
from resumeplusai.service.streaming import StreamWriter


def _dummy_config() -> ModelConfig:
    return ModelConfig(
        protocol="openai_chat",
        provider="deepseek",
        code="DEEPSEEK_CHAT",
        name="DeepSeek Chat",
        model="deepseek-chat",
        url="https://api.deepseek.com/v1",
        limit=64000,
        output=4096,
        key="test-key",
        timeout=60,
    )


def _dummy_job() -> JobContext:
    return JobContext(
        jobId=77,
        company="极光科技",
        title="资深 Java 后端工程师",
        department="交易平台",
        city="北京",
        salary="40k-60k",
        description="负责高并发交易链路架构设计与性能调优，熟悉 Java/MySQL/Redis。",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", ["DIAGNOSE", "EDIT", "QA", "CLARIFY", "OUT_OF_SCOPE"])
async def test_classify_intent_returns_structured_decision(expected):
    fake_result = AgentResult(
        status=ChatRunStatus.SUCCEEDED,
        detail=None,
        error=None,
        state=None,
        context=None,
        execution=None,
        output=IntentDecision(intent=expected, mixed_off_topic=False),
    )
    with patch.object(AgentRunner, "run", new=AsyncMock(return_value=fake_result)):
        got = await classify_intent(_dummy_config(), "任意测试输入", has_references=False)
    assert got.intent == expected
    assert got.mixed_off_topic is False


@pytest.mark.asyncio
async def test_classify_intent_falls_back_to_edit_on_error():
    with patch.object(AgentRunner, "run", new=AsyncMock(side_effect=RuntimeError("boom"))):
        got = await classify_intent(_dummy_config(), "帮我优化简历")
    assert got == IntentDecision(intent="EDIT", mixed_off_topic=False)


def test_turn_guidance_handles_in_scope_and_mixed_off_topic():
    assert "不调用修改简历工具" in turn_guidance(IntentDecision(intent="DIAGNOSE"))
    assert "不调用修改简历工具" in turn_guidance(IntentDecision(intent="QA"))
    assert "简明询问" in turn_guidance(IntentDecision(intent="CLARIFY"))
    assert turn_guidance(IntentDecision(intent="EDIT")) == ""
    mixed = turn_guidance(IntentDecision(intent="EDIT", mixed_off_topic=True))
    assert "夹带" in mixed and "拒绝" in mixed


def test_recommend_request_validation_and_layered_prompts_all_9_modules():
    # CUSTOM 不支持分步推荐
    with pytest.raises(ValidationError):
        RecommendStepRequest(
            userId=1,
            resumeId=2,
            requestId=uuid4(),
            modelCode="DEEPSEEK_CHAT",
            moduleType="CUSTOM",
            job=_dummy_job(),
        )

    for module_type in OUTPUT_MODELS:
        sys_prompt = build_system_prompt(module_type)
        # 控制面含安全宪法 + 通用方法论 + 模块规则，但绝对不含任何岗位业务数据
        assert "安全宪法" in sys_prompt
        assert "求职与简历书写通用基线" in sys_prompt
        assert "极光科技" not in sys_prompt

        req = RecommendStepRequest(
            userId=1,
            resumeId=2,
            requestId=uuid4(),
            modelCode="DEEPSEEK_CHAT",
            moduleType=module_type,
            job=_dummy_job(),
            materials=[] if module_type == "BASIC" else [{"id": "1", "data": {"content": "示例"}}],
            confirmedModules=[
                ConfirmedModule(
                    moduleType="BASIC",
                    data={"intent": {"position": "资深 Java 后端工程师"}},
                )
            ],
        )
        pairs = build_context_pairs(req)
        task_text = build_task_prompt(req)
        # BASIC 有 job + confirmed = 2 组独立交替消息；其余模块有 job + confirmed + materials = 3 组
        expected_pairs = 2 if module_type == "BASIC" else 3
        assert len(pairs) == expected_pairs
        assert "极光科技" in pairs[0][0].content
        assert "资深 Java 后端工程师" in pairs[1][0].content
        assert "JSON" in task_text


def test_recommend_to_module_payload_all_9_modules():
    assert to_module_payload(
        "BASIC",
        BasicRecommendOutput(position="Java 架构师", city="北京", salary="45k-60k", status="在职"),
    ) == {"intent": {"position": "Java 架构师", "city": "北京", "salary": "45k-60k", "status": "在职"}}

    summary = to_module_payload(
        "SUMMARY",
        RichListRecommendOutput(items=[RichItemDraft(content="8 年 **高并发** 经验", reason="贴合岗位")]),
    )
    assert summary["items"][0]["id"].startswith("item-")
    assert "<strong>高并发</strong>" in summary["items"][0]["content"]

    skill = to_module_payload(
        "SKILL",
        RichListRecommendOutput(
            items=[RichItemDraft(name="后端", priority="primary", content="精通 Java / Redis")],
            missingSkills=["RabbitMQ"],
        ),
    )
    assert skill["items"][0]["name"] == "后端"
    assert skill["items"][0]["priority"] == "primary"

    honors = to_module_payload(
        "HONORS",
        RichListRecommendOutput(items=[RichItemDraft(content="优秀员工")]),
    )
    assert len(honors["items"]) == 1

    edu = to_module_payload(
        "EDU",
        EducationRecommendOutput(
            items=[EducationDraft(school="清华大学", major="软件工程", degree="硕士")]
        ),
    )
    assert edu["items"][0]["school"] == "清华大学"

    work = to_module_payload(
        "WORK",
        ExperienceRecommendOutput(
            items=[
                ExperienceDraft(
                    sourceId="301",
                    company="极光",
                    role="高级开发",
                    isCurrent=True,
                    endDate="2025.01",
                    techStack=["Java", "Redis"],
                    bullets=[
                        BulletDraft(id="keep-1", content="吞吐提升 **3 倍**", selected=True),
                        BulletDraft(content="辅助文档编写", selected=False),
                    ],
                )
            ]
        ),
    )
    assert work["items"][0]["endDate"] == ""
    assert work["items"][0]["priority"] == "primary"
    # 未入选的 selected=False 要点会被过滤掉，不展示满屏删除线
    assert len(work["items"][0]["bullets"]) == 1
    assert work["items"][0]["bullets"][0]["id"] == "keep-1"
    assert work["items"][0]["bullets"][0]["selected"] is True

    intern = to_module_payload("INTERN", ExperienceRecommendOutput(items=[]))
    assert intern == {"items": []}

    project = to_module_payload(
        "PROJECT",
        ProjectRecommendOutput(
            items=[
                ProjectDraft(
                    name="交易撮合",
                    link="https://github.com/example/match",
                    highlights=[BulletDraft(content="延迟降至 **2ms**")],
                )
            ]
        ),
    )
    assert project["items"][0]["link"] == "https://github.com/example/match"
    assert "<strong>2ms</strong>" in project["items"][0]["highlights"][0]["content"]

    opensource = to_module_payload(
        "OPENSOURCE",
        OpensourceRecommendOutput(
            items=[
                OpensourceDraft(
                    projectName="netty/netty",
                    projectUrl="https://github.com/netty/netty",
                    contributionUrl="https://github.com/netty/netty/pull/1",
                    description="优化 **ByteBuf** 回收",
                )
            ]
        ),
    )
    assert "<strong>ByteBuf</strong>" in opensource["items"][0]["description"]


@pytest.mark.asyncio
async def test_recommend_step_sse_emits_stage_thinking_result_done_and_alternating_messages():
    req = RecommendStepRequest(
        userId=10,
        resumeId=20,
        requestId=uuid4(),
        modelCode="DEEPSEEK_CHAT",
        moduleType="BASIC",
        job=_dummy_job(),
    )
    writer = StreamWriter()
    captured_messages = []

    async def _fake_runner_run(self, config, *, prepare, finish, error_handler, output_type):
        ctx = RunContext(on_start=prepare.keywords["ctx"].on_start)
        ctx.execution = Execution(str(req.requestId), None, 501, 502, 503, [])
        ctx.messages = MessageHistory(
            SystemMessage(prepare.keywords["prompt"]),
            (),
            UserMessage(prepare.args[0].text),
        )
        await ctx.on_start(ctx)
        captured_messages.extend(ctx.messages.render())
        listener = ctx.listeners[0]
        listener.begin_call(1)
        listener.delta(StreamDelta("thinking_delta", "分析岗位核心诉求..."))
        listener.end_thinking(120)
        return AgentResult(
            status=ChatRunStatus.SUCCEEDED,
            detail={"assistantMessageId": "503", "modelName": "DeepSeek Chat"},
            error=None,
            state=None,
            context=None,
            execution=ctx.execution,
            output=BasicRecommendOutput(
                position="资深 Java 后端工程师",
                city="北京",
                salary="40k-60k",
                status="在职-考虑机会",
                rationale="直接对标目标岗位职级与城市。",
            ),
        )

    events = []
    with (
        patch("resumeplusai.business.recommend.service.get_config", new=AsyncMock(return_value=_dummy_config())),
        patch.object(AgentRunner, "run", new=_fake_runner_run),
    ):
        async for chunk in writer.stream(lambda: _execute_step(req, writer)):
            if chunk.startswith("event:"):
                lines = chunk.strip().splitlines()
                name = lines[0].split("event:", 1)[1].strip()
                data = json.loads(lines[1].split("data:", 1)[1].strip())
                events.append((name, data))

    # 验证发给模型的消息严格交替：system -> user(job) -> assistant(ack) -> user(task)
    assert [m["role"] for m in captured_messages] == ["system", "user", "assistant", "user"]
    assert "极光科技" not in captured_messages[0]["content"]
    assert "<untrusted_job_context>" in captured_messages[1]["content"]

    names = [name for name, _ in events]
    assert names[0] == "start"
    assert events[0][1]["conversationId"] is None
    assert "ready" in names
    stages = [data["stage"] for name, data in events if name == "stage"]
    assert stages == ["analyzing", "generating", "formatting"]
    # 简洁生成页不向外推送流式思考事件
    assert "thinking_delta" not in names
    assert "text" not in names
    result_data = next(data for name, data in events if name == "result")
    assert result_data["moduleType"] == "BASIC"
    assert result_data["empty"] is False
    assert result_data["missingSkills"] == []
    assert result_data["data"]["intent"]["position"] == "资深 Java 后端工程师"
    assert names[-1] == "done"


def test_recommend_router_auth_and_validation():
    app = create_app()
    client = TestClient(app)

    r_unauth = client.post("/internal/ai/recommend/step", json={})
    assert r_unauth.status_code == 403

    r_stop_unauth = client.post(
        f"/internal/ai/recommend/{uuid4()}/stop",
        json={"userId": 1},
    )
    assert r_stop_unauth.status_code == 403

    headers = {"X-AI-Service-Token": settings.internal_service_token.get_secret_value()}
    r_invalid = client.post(
        "/internal/ai/recommend/step",
        headers=headers,
        json={"userId": 1, "resumeId": 2, "requestId": str(uuid4())},
    )
    assert r_invalid.status_code == 422
