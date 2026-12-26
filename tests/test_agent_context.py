import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from resumeplusai.agent.checkpoint import ProgressCheckpointer
from resumeplusai.agent.loop import AgentLoop
from resumeplusai.agent.messages import (
    AssistantMessage,
    MessageHistory,
    SystemMessage,
    UserMessage,
)
from resumeplusai.agent.policy import ExecutionPolicy
from resumeplusai.agent.state import AgentState
from resumeplusai.agent.tools.context import ToolContext
from resumeplusai.agent.tools.contracts import ToolOutcome, ToolRequest
from resumeplusai.agent.tools.executor import ToolExecutor
from resumeplusai.agent.tools.registry import ToolRegistry
from resumeplusai.core.contracts import ChatError, ModelConfig
from resumeplusai.llm import client
from resumeplusai.service import context_service


@pytest.fixture
def config():
    return ModelConfig(
        protocol="openai_chat",
        provider="QWEN",
        code="QWEN4_MAX",
        name="demo",
        model="demo",
        url="https://mock.invalid/v1",
        limit=200000,
        output=100,
        key="fake",
        timeout=5,
    )


@pytest.mark.asyncio
async def test_no_temporary_trimming_on_oversize_input(config):
    def pair(question, answer):
        return [
            SimpleNamespace(role="user", content=question),
            SimpleNamespace(role="assistant", content=answer, input_tokens=190000),
        ]

    rows = pair("x" * 40000, "y" * 40000) + pair("x" * 1000, "y" * 1000)
    req = SimpleNamespace(text="z" * 130000, userId=1, resumeId=1, requestId="test")
    with pytest.raises(ChatError) as err:
        await context_service.prepare(config, rows, req)
    assert err.value.code == "CONTEXT_LIMIT"
    req.text = "short"
    before, selected = await context_service.prepare(config, rows, req)
    assert before.allowed and selected == rows
    with pytest.raises(ChatError, match="65%"):
        await context_service.prepare(config, rows * 2, req)


def test_incomplete_or_duplicate_results_cannot_pollute_history():
    messages = MessageHistory(SystemMessage("rules"), (), UserMessage("question"))
    batch = AssistantMessage(
        "", (ToolRequest("a", "lookup", {}, 0), ToolRequest("b", "lookup", {}, 1))
    )
    first = ToolOutcome("a", "SUCCEEDED", "one")
    second = ToolOutcome("b", "SUCCEEDED", "two")
    for invalid in ([first], [first, first]):
        with pytest.raises(ChatError):
            messages.append_exchange(batch, invalid)
        assert len(messages.render()) == 2
    messages.append_exchange(batch, [second, first])
    assert [item["content"] for item in messages.render()[-2:]] == ["one", "two"]


class Price(BaseModel):
    amount: int


class PriceService:
    def __init__(self):
        self.queries = []

    def lookup(self, product):
        self.queries.append(product)
        return Price(amount=15)


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat", [True, False])
async def test_independent_business_recovery_and_empty_final_prompt(
    config, monkeypatch, repeat
):
    registry = ToolRegistry()
    service = PriceService()

    @registry.tool(read_only=True)
    async def lookup(ctx: ToolContext, product: str) -> Price:
        """Look up the price."""
        return ctx.require(PriceService).lookup(product)

    state = AgentState(
        1, 1, MessageHistory(SystemMessage("rules"), (), UserMessage("price?"))
    )
    checkpoint = ProgressCheckpointer(state, AsyncMock())
    events = Mock()
    tools = ToolExecutor(
        {PriceService: service}, events.tool, checkpoint, tools=registry
    )
    agent = AgentLoop(
        config,
        state,
        "call",
        tools,
        checkpoint,
        events,
        lambda: "",
        ExecutionPolicy(max_model_calls=5 if repeat else 3),
    )
    inputs = []

    async def stream(sdk, config, messages, tools, meta):
        inputs.append(messages)
        step = len(inputs)
        if step == 2:
            assert "INVALID_ARGUMENT" in messages[-1]["content"]
        if step == 3:
            assert json.loads(messages[-1]["content"])["data"] == {"amount": 15}
        if step == (5 if repeat else 3):
            assert tools is None
            assert [m["role"] for m in messages] == [
                "system",
                "user",
                "assistant",
                "tool",
                "assistant",
                "tool",
            ] + (["assistant", "tool"] * 2 if repeat else [])
            meta.finish_reason = "stop"
            yield {"content": "15"}, False
            return
        assert [t["function"]["name"] for t in tools] == ["lookup"]
        meta.finish_reason = "tool_calls"
        args = {} if step == 1 else {"product": "book"}
        yield (
            {
                "tool_calls": [
                    {
                        "id": str(step),
                        "index": 0,
                        "function": {"name": "lookup", "arguments": json.dumps(args)},
                    }
                ]
            },
            False,
        )

    monkeypatch.setattr(client, "stream", stream)
    await agent.run()
    assert service.queries == ["book"]
    assert state.messages.render()[-1] == {"role": "assistant", "content": "15"}
