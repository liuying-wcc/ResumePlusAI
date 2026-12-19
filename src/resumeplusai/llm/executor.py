from uuid import uuid4
import json
from ..database.base import now
from ..services.resume_tools import TOOLS, MAX_TOOLS, parse_calls, execute_tools, should_finalize
import asyncio
from datetime import UTC, datetime

from ..pricing.calculator import apply_pricing
from collections.abc import AsyncIterator
from contextlib import aclosing

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from openai import AuthenticationError, APIError, APITimeoutError, RateLimitError

from ..core.exceptions import ChatError
from ..prompts.chat_prompt import SYSTEM_PROMPT
from ..schemas.model import ModelResult
from ..schemas.stream import StreamDelta
from .thinking import ThinkingClock
from .base import Adapter
from .token_counter import validate
from .usage import collect


MAX_MODEL_CALLS = 5
FINAL_PROMPT = """
现在是本轮最后一次回答，不允许再请求工具。请根据本轮已经取得的材料直接回答。
若依据不足，明确指出缺少的内容，不能假装已经读取，也不能编造事实。"""


class ModelExecutor:
    """一次模型尝试。创建客户端和输入校验均不发起推理。"""

    def __init__(self, adapter: Adapter, text: str):
        self.adapter = adapter
        self.config = adapter.config
        self.text = text
        self.result = ModelResult()
        self.thinking = ThinkingClock(self.result)
        self.started = False
        self.history = []
        validate(self.config, SYSTEM_PROMPT, text)
        self.model = adapter.create()

    async def stream(self) -> AsyncIterator[StreamDelta]:
        if self.started:
            raise RuntimeError("同一执行器不能重复发起模型请求")
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        messages.extend((HumanMessage if r.role == "user" else AIMessage)(content=r.content)
                        for r in self.history)
        messages += [HumanMessage(content=self.text)]
        self.started = True
        self.cache = {}
        refs = []
        finalize = False
        for number in range(1, MAX_MODEL_CALLS + 1):
            finalize = finalize or number == MAX_MODEL_CALLS or len(self.result.tools) >= MAX_TOOLS
            if finalize:
                messages[0] = SystemMessage(content=SYSTEM_PROMPT + FINAL_PROMPT)
            await asyncio.to_thread(validate,self.config,"" if finalize else json.dumps(TOOLS,ensure_ascii=False),
                                    *(str(m) for m in messages))
            item = ModelResult()
            self.phase_clock = ThinkingClock(item)
            self.feed.call_no = number
            call = dict(call_id=self.initial_id if number==1 else str(uuid4()),call_no=number,
                        started_at=now(),finished_at=None,status="RUNNING",result=item,
                        requests=[],final_only=finalize,refs=refs.copy(),error_code=None)
            self.result.calls.append(call)
            await self.checkpoint()
            parts = {}
            reasoning = []
            try:
                async with aclosing(self.attempt(messages,item,parts,reasoning,finalize)) as attempt:
                    async for delta in attempt:
                        yield delta
                reason = item.metadata.finish_reason
                if finalize and (parts or reason == "tool_calls"):
                    raise ChatError("MODEL_LIMIT","模型未按要求结束工具调用，请缩小问题范围")
                if parts and reason in ("tool_calls","stop"):
                    call["requests"] = parse_calls(parts)
                elif reason != "stop" or not item.length:
                    raise ChatError("INCOMPLETE","模型没有返回完整回答")
                call["status"]="SUCCEEDED"
            except BaseException as exc:
                call["status"]="CANCELLED" if isinstance(exc,asyncio.CancelledError) else "FAILED"
                call["error_code"]=getattr(exc,"code",call["status"])
                raise
            finally:
                call["finished_at"]=now()
                self.thinking.finish()
                self.phase_clock.finish()
                self.feed.end_thinking(str(self.message_id), item.thinking_duration_ms)
            await self.checkpoint()
            if not call["requests"]:
                return
            # 保留已完成的工具消息对，未执行的请求仅进调用明细，不能作为缺少结果的 AIMessage 回传。
            if should_finalize(self, call["requests"]):
                if not self.cache:
                    raise ChatError("TOOL_LIMIT","本轮读取次数已达上限，请缩小问题范围")
                finalize = True
                continue
            messages.append(AIMessage(content=item.content,tool_calls=call["requests"],
                            additional_kwargs={"reasoning_content":"".join(reasoning)} if reasoning else {}))
            outputs = await execute_tools(self,call,self.checkpoint)
            finalize = self.result.candidate is not None
            messages.extend(outputs)
            refs.extend([call["call_id"],*(m.tool_call_id for m in outputs)])

    async def attempt(self,messages,item,parts,reasoning,finalize):
        started = datetime.now(UTC)
        apply_pricing(self.config,item,started)
        try:
            async with asyncio.timeout(self.config.timeout), aclosing(self.model.astream(messages, **({} if finalize else {"tools": TOOLS}))) as chunks:
                async for chunk in chunks:
                    if collect(chunk,item.metadata,self.adapter):
                        apply_pricing(self.config,item,started)
                    self.result.metadata = item.metadata
                    self.result.estimated_cost = item.estimated_cost
                    self.result.actual_cost = item.actual_cost
                    self.result.currency = item.currency
                    self.result.pricing_snapshot = item.pricing_snapshot
                    for piece in chunk.tool_call_chunks:
                        index = piece.get("index") or 0
                        part = parts.setdefault(index,dict(name="",args="",id=""))
                        for key in part:
                            part[key] += piece.get(key) or ""
                        if len(parts)>32 or len(part["args"])>(65536 if part["name"]=="submit_resume_patch" else 4096):
                            raise ChatError("TOOL_LIMIT","本轮工具请求超出限制")
                    thinking = chunk.response_metadata.get("display_thinking")
                    if thinking and not item.length:
                        reasoning.append(thinking)
                        self.phase_clock.append(thinking)
                        self.thinking.append(thinking)
                        yield StreamDelta("thinking_delta",thinking)
                    if isinstance(chunk.content,str) and chunk.content:
                        self.thinking.finish()
                        self.phase_clock.finish()
                        item.append(chunk.content)
                        self.result.append(chunk.content)
                        yield StreamDelta("text",chunk.content)
        except (APITimeoutError, TimeoutError) as exc:
            raise ChatError("MODEL_TIMEOUT", "模型响应超时") from exc
        except RateLimitError as exc:
            raise ChatError("MODEL_RATE_LIMIT", "模型请求过于频繁，请稍后再试") from exc
        except AuthenticationError as exc:
            raise ChatError("MODEL_AUTH_FAILED", "模型服务认证失败") from exc
        except APIError as exc:
            raise ChatError("MODEL_UNAVAILABLE", "模型服务暂不可用") from exc
