"""仅使用模拟模型和内存保存，测试 Runner 生命周期与结构化任务。"""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from resumeplusai.agent.messages import MessageHistory, SystemMessage, UserMessage
from resumeplusai.agent.policy import ExecutionPolicy
from resumeplusai.agent.runner import AgentRunner, RunContext
from resumeplusai.agent.tools.context import ToolContext
from resumeplusai.core.contracts import ChatError, ChatRunStatus, ModelConfig
from resumeplusai.llm import client


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(client, "client", lambda config: nullcontext())
    return ModelConfig(
        "openai_chat",
        "QWEN",
        "QWEN4_MAX",
        "mock",
        "mock",
        "https://mock.invalid",
        200000,
        100,
        "fake",
        5,
    )


def task(text, **kwargs):
    return RunContext(
        messages=MessageHistory(SystemMessage("rules"), (), UserMessage(text)), **kwargs
    )


@pytest.mark.asyncio
async def test_reuse_isolated_run_state_storage_and_observers(config, monkeypatch):
    async def stream(sdk, config, messages, tools, meta):
        assert tools is None
        await asyncio.sleep(0)
        meta.finish_reason = "stop"
        yield {"content": messages[-1]["content"]}, False

    monkeypatch.setattr(client, "stream", stream)
    runner = AgentRunner()
    broken = Mock()
    broken.delta.side_effect = RuntimeError("broken")
    listener = Mock()
    a = task("first", listeners=[broken, listener], save=AsyncMock())
    b = task("second", save=AsyncMock())
    results = await asyncio.gather(*(runner.run(config, context=ctx) for ctx in (a, b)))
    assert [r.output for r in results] == ["first", "second"]
    assert all(r.status == ChatRunStatus.SUCCEEDED for r in results)
    assert a.state is not b.state
    assert a.call_id != b.call_id
    assert listener.delta.call_args.args[0].text == "first"
    for ctx in a, b:
        assert ctx.save.await_args_list[0].args[0].model_calls[0]["status"] == "RUNNING"
        assert ctx.save.await_args_list[1].args[0].content == ctx.messages.user.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exception", [asyncio.CancelledError(), RuntimeError("internal")]
)
async def test_start_failure_releases_execution(config, exception):
    ctx = task("test", on_start=AsyncMock(side_effect=exception))
    prepare = AsyncMock(return_value=ctx)

    async def finish(ctx, snapshot, error):
        assert snapshot is None
        assert "internal" not in str(error)
        status = (
            ChatRunStatus.CANCELLED
            if error.code == "CANCELLED"
            else ChatRunStatus.FAILED
        )
        return status, 1, error.code

    complete = AsyncMock(side_effect=finish)
    result = await AgentRunner().run(
        config,
        prepare=prepare,
        finish=complete,
        error_handler=lambda exc: ChatError("FAILED", "failed"),
    )
    complete.assert_awaited_once()
    assert result.detail == 1 and result.output is None and result.error
    assert result.status == (
        ChatRunStatus.CANCELLED
        if isinstance(exception, asyncio.CancelledError)
        else ChatRunStatus.FAILED
    )


class Ticket(BaseModel):
    number: int


@pytest.mark.asyncio
@pytest.mark.parametrize("valid,budget", [(True, 4), (False, 4), (False, 3)])
async def test_structured_corrections_never_resubmit_tool(
    config, monkeypatch, valid, budget
):
    listener = Mock()
    ctx = task("ticket", listeners=[listener])
    writes = []

    @ctx.tools.tool
    async def issue(context: ToolContext) -> Ticket:
        """Issue ticket."""
        writes.append(1)
        return Ticket(number=2)

    requests = []

    async def stream(sdk, config, messages, tools, meta):
        requests.append(messages)
        assert "JSON Schema" in messages[0]["content"]
        if len(requests) == 1:
            meta.finish_reason = "tool_calls"
            yield (
                {
                    "tool_calls": [
                        {
                            "id": "id",
                            "index": 0,
                            "function": {"name": "issue", "arguments": "{}"},
                        }
                    ]
                },
                False,
            )
            return
        if len(requests) > 2:
            assert tools is None
            assert messages[-1]["role"] == "user"
            assert "private" not in messages[-1]["content"]
        meta.finish_reason = "stop"
        yield (
            {
                "content": '{"number":2}'
                if valid and len(requests) == 4
                else '{"number":"private"}'
            },
            False,
        )

    monkeypatch.setattr(client, "stream", stream)
    result = await AgentRunner(ExecutionPolicy(max_model_calls=budget)).run(
        config, context=ctx, output_type=Ticket
    )
    assert writes == [1]
    assert len(requests) == budget
    listener.delta.assert_not_called()
    if valid:
        assert result.output == Ticket(number=2)
    else:
        assert result.output is None and result.error.code == "INVALID_OUTPUT"


@pytest.mark.asyncio
async def test_retry_transient_progress_without_losing_terminal_snapshot(
    config, monkeypatch
):
    retried = asyncio.Event()
    snapshots = []

    async def save(progress):
        snapshots.append(progress)
        if len(snapshots) == 2:
            raise OSError()
        if len(snapshots) == 3:
            retried.set()

    async def stream(sdk, config, messages, tools, meta):
        yield {"content": "part"}, False
        await asyncio.wait_for(retried.wait(), timeout=2)
        meta.finish_reason = "stop"
        yield {"content": "ial"}, False

    monkeypatch.setattr(client, "stream", stream)
    ctx = task("test", save=save)
    result = await AgentRunner(ExecutionPolicy(flush_interval_ms=5)).run(
        config, context=ctx
    )
    assert result.output == "partial"
    assert [s.content for s in snapshots] == ["", "part", "part", "partial"]
    assert snapshots[2].model_calls[0]["status"] == "RUNNING"
    assert snapshots[3].model_calls[0]["status"] == "SUCCEEDED"


@pytest.mark.asyncio
async def test_critical_failure_prevents_billing(config, monkeypatch):
    stream = Mock()
    monkeypatch.setattr(client, "stream", stream)
    ctx = task("test", save=AsyncMock(side_effect=OSError()))
    result = await AgentRunner().run(
        config,
        context=ctx,
        error_handler=lambda exc: ChatError("SAVE_FAILED", "failed"),
    )
    assert result.error.code == "SAVE_FAILED"
    stream.assert_not_called()
