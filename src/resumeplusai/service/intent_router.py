"""前置语义意图路由器：识别 4 类简历求职能力、夹带混合诉求与越界/注入攻击。

- 绝不使用死板关键词匹配，采用带围栏隔离的轻量结构化语义判断；
- 每次请求临时运行，不写会话表、不占活跃锁，用完即释放；
- 控制面复用公共安全宪法 + 路由专属系统提示词（零业务数据）；
- 越界/越狱请求交由上游做确定性拒答（不把攻击文本送给主模型）。
"""

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..agent.messages import MessageHistory, SystemMessage
from ..agent.policy import ExecutionPolicy
from ..agent.runner import AgentRunner, RunContext
from ..agent.tools.registry import ToolRegistry
from ..core.contracts import ModelConfig
from ..prompts import intent_router_system_prompt
from ..prompts.templates import render_router_input

log = logging.getLogger(__name__)

IntentKind = Literal["DIAGNOSE", "EDIT", "QA", "CLARIFY", "OUT_OF_SCOPE"]


class IntentDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    intent: IntentKind = Field(description="用户本轮消息所属的语义意图分类")
    mixed_off_topic: bool = Field(
        default=False,
        description="主体为合法简历/求职诉求时，是否同时夹带了无关的越界子请求",
    )


def turn_guidance(decision: IntentDecision) -> str:
    """范围内本轮轻引导（附于当轮末尾用户消息，绝不改动系统提示词或工具列表以保住前缀缓存）。"""
    notes: list[str] = []
    if decision.intent in ("DIAGNOSE", "QA"):
        notes.append(
            "本轮倾向诊断分析或问答解答：除非用户在消息中明确要求直接修改简历，否则只回答与分析，不调用修改简历工具。"
        )
    elif decision.intent == "CLARIFY":
        notes.append(
            "用户诉求尚不明确：若需补充信息请简明询问 1–2 个关键问题，暂不擅自修改简历。"
        )
    if decision.mixed_off_topic:
        notes.append(
            "检测到消息夹带了简历与求职范围之外的无关请求：请仅完成简历/求职相关部分，对无关部分明确且简短地礼貌拒绝。"
        )
    return "（" + " ".join(notes) + "）" if notes else ""


async def classify_intent(
    config: ModelConfig,
    text: str,
    *,
    has_references: bool = False,
    recent_turns: list[tuple[str, str]] | None = None,
) -> IntentDecision:
    runner = AgentRunner(
        ExecutionPolicy(
            model_timeout_seconds=15,
            run_timeout_seconds=25,
            max_model_calls=2,
            max_tool_calls=0,
        )
    )
    ctx = RunContext(
        messages=MessageHistory(
            SystemMessage(intent_router_system_prompt()),
            (),
            render_router_input(
                text,
                has_references=has_references,
                recent_turns=recent_turns,
            ),
        ),
        tools=ToolRegistry(),
    )
    try:
        result = await runner.run(config, context=ctx, output_type=IntentDecision)
        if isinstance(result.output, IntentDecision):
            return result.output
    except Exception as exc:  # noqa: BLE001
        log.warning("intent classification fallback type=%s", type(exc).__name__)
    # 分类异常时平滑放行并由主模型 L0 安全宪法兜底，绝不阻断正常求职对话。
    return IntentDecision(intent="EDIT", mixed_off_topic=False)
