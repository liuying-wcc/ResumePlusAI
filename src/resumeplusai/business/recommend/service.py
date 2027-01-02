"""新建简历「AI 分步推荐」单步流式编排（复用 stored_run.run_task + 真实 SSE 阶段与思考流）。"""

import asyncio
import logging
from functools import partial

from sqlalchemy.exc import SQLAlchemyError

from ...agent.policy import ExecutionPolicy
from ...agent.runner import AgentRunner, RunContext
from ...core.contracts import ChatError
from ...core.settings import settings
from ...prompts.templates import append_context_pairs
from ...schema.dto import RecommendStepRequest, RunRequest
from ...service import run_service
from ...service.model_service import get_config
from ...service.stored_run import finish_run, prepare_run
from ...service.streaming import Broadcast, StreamWriter, cancel_local, event
from ..resume.schemas import LABELS
from .prompts import build_context_pairs, build_system_prompt, build_task_prompt
from .schemas import OUTPUT_MODELS, to_module_payload

log = logging.getLogger(__name__)


class _RecommendStreamEvents:
    """将模型思考流实时转发给前端进度卡片，隐藏原始 JSON 文本直到结构校验通过后以 result 事件发出。"""

    def __init__(self, feed: Broadcast, message_id: int, label: str):
        self.feed = feed
        self.message_id = str(message_id)
        self.label = label

    def begin_call(self, number: int):
        self.feed.call_no = number
        if number == 1:
            self.feed.publish(
                event("stage", stage="generating", label=f"正在生成「{self.label}」定制建议")
            )
        else:
            self.feed.publish(
                event("stage", stage="refining", label=f"正在校准「{self.label}」输出结构")
            )

    def delta(self, part):
        if part.kind == "thinking_delta":
            self.feed.publish(None, part.text, self.message_id, "thinking_delta")

    def end_thinking(self, duration_ms: int):
        self.feed.end_thinking(self.message_id, duration_ms)

    def tool(self, kind: str, **data):
        pass


def stream_recommend_step(req: RecommendStepRequest):
    writer = StreamWriter()
    return writer.stream(partial(_execute_step, req, writer))


async def stop_recommend(uid: int, request_id: str):
    await cancel_local(uid, request_id)
    return await run_service.cancel(uid, request_id)


def _safe_error(exc: Exception) -> ChatError:
    log.warning("recommend step failed type=%s", type(exc).__name__)
    if isinstance(exc, SQLAlchemyError):
        return ChatError("SAVE_FAILED", "无法记录本次推荐任务")
    return ChatError("AI_UNAVAILABLE", "AI 推荐服务暂不可用，请稍后重试")


async def _execute_step(req: RecommendStepRequest, writer: StreamWriter):
    label = LABELS.get(req.moduleType, req.moduleType)
    output_model = OUTPUT_MODELS[req.moduleType]
    system_prompt = build_system_prompt(req.moduleType)
    context_pairs = build_context_pairs(req)
    task_prompt = build_task_prompt(req)

    # 独立任务：conversationId=None（不污染对话历史），同时正常记录 ai_run + ai_model_call 计入全局用量。
    task_req = RunRequest(
        userId=req.userId,
        requestId=req.requestId,
        clientMessageId=f"rec-{req.requestId}",
        conversationId=None,
        modelCode=req.modelCode,
        text=task_prompt,
    )

    async def on_start(ctx: RunContext):
        execution = ctx.execution
        writer.feed.attach(req.userId, execution.request)
        writer.control.register(req.userId, execution.request)
        ctx.listeners.append(_RecommendStreamEvents(writer.feed, execution.assistant, label))
        ctx.messages.history = append_context_pairs(ctx.messages.history, context_pairs)
        await writer.ready(execution)
        await writer.stage("analyzing", f"正在结合目标岗位与前序上下文分析「{label}」")

    async def finish(ctx: RunContext, snapshot, error):
        writer.control.begin_finalization()
        try:
            return await finish_run(task_req, ctx, snapshot, error)
        finally:
            writer.control.release()

    runner = AgentRunner(
        ExecutionPolicy(
            model_timeout_seconds=settings.model_timeout_seconds,
            run_timeout_seconds=settings.chat_timeout_seconds,
            flush_interval_ms=settings.message_flush_interval_ms,
            max_model_calls=3,
        )
    )

    try:
        config = await get_config(req.modelCode, req.userId, settings)
        ctx = RunContext(on_start=on_start)
        result = await runner.run(
            config,
            prepare=partial(
                prepare_run, task_req, ctx=ctx, prompt=system_prompt, standalone=True
            ),
            finish=finish,
            error_handler=_safe_error,
            output_type=output_model,
        )
    except run_service.Replay as replay:
        return await writer.replay(replay.payload)
    except asyncio.CancelledError:
        return await writer.error(ChatError("CANCELLED", "已停止生成"))
    except TimeoutError:
        return await writer.error(ChatError("CHAT_TIMEOUT", "当前步骤生成超时，请重试"))
    except ChatError as exc:
        return await writer.error(exc)
    except Exception as exc:  # noqa: BLE001
        return await writer.error(_safe_error(exc))

    if result.error:
        return await writer.error(result.error, result.detail)

    if not isinstance(result.output, output_model):
        return await writer.error(ChatError("AI_UNAVAILABLE", "推荐结果格式校验未通过，请重试"), result.detail)

    await writer.stage("formatting", f"正在整理「{label}」推荐结果")
    payload = to_module_payload(req.moduleType, result.output)
    is_empty = (
        not any(payload["intent"].values())
        if req.moduleType == "BASIC"
        else len(payload.get("items") or []) == 0
    )
    await writer.result(
        requestId=str(req.requestId),
        moduleType=req.moduleType,
        data=payload,
        rationale=(getattr(result.output, "rationale", "") or "").strip(),
        empty=is_empty,
    )
    await writer.done(result.detail or {}, config.limit, None)
