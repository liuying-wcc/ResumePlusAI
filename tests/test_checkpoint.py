import json
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from resumeplusai.agent.checkpoint import ProgressCheckpointer
from resumeplusai.agent.messages import MessageHistory, SystemMessage, UserMessage
from resumeplusai.agent.state import AgentState
from resumeplusai.agent.tools.contracts import ToolCall, ToolOutcome, ToolRequest
from resumeplusai.core.contracts import MessageRole, MessageStatus, now
from resumeplusai.schema.model import AiMessage
from resumeplusai.service import message_service


@pytest.fixture
def state():
    return AgentState(
        1, 2, MessageHistory(SystemMessage("system"), (), UserMessage("ask"))
    )


@pytest.mark.asyncio
async def test_incremental_progress_preserves_order_usage_and_terminal_text(
    state, monkeypatch
):
    models, tools = AsyncMock(), AsyncMock()
    monkeypatch.setattr(message_service.model_call_mapper, "upsert", models)
    monkeypatch.setattr(message_service.tool_call_mapper, "upsert", tools)
    message = AiMessage(
        id=3,
        role=MessageRole.ASSISTANT,
        content="",
        run_id=1,
        model="model",
        provider="test",
        request_params={"modelCode": "CODE"},
        input_message_ids=["1", "2"],
    )
    monkeypatch.setattr(
        message_service.messages, "assistant", AsyncMock(return_value=message)
    )

    monkeypatch.setattr(
        message_service.messages, "model_segment", AsyncMock(return_value=3)
    )
    monkeypatch.setattr(
        message_service.messages, "input_ids", AsyncMock(return_value=[])
    )

    async def save(progress):
        message_service.snapshot(message, progress, "initial")
        await message_service.persist(None, message, progress)
        # 下一事务读取的是 JSON 摘要，不能依赖内存中上一次的模型输出对象。
        message.details = json.loads(json.dumps(message.details))

    checkpoint = ProgressCheckpointer(state, save)
    first = state.start_call("initial", False)
    await checkpoint()
    first.output.append("A")
    first.output.metadata.update_usage({"input_tokens": 11, "output_tokens": 2})
    first.output.estimated_cost = Decimal("0.1000000001")
    first.status = "SUCCEEDED"
    await checkpoint()

    for i in [1, 2]:
        request = ToolRequest(str(i), "read", {"value": i}, i - 1)
        state.tool_calls.append(ToolCall(request, first.call_id, 1, i, "read"))
    await checkpoint()
    for i in [2, 1]:
        state.tool_calls[i - 1].outcome = ToolOutcome(
            str(i),
            "SUCCEEDED",
            data={"value": i},
            summary={"sections": i, "internal": "private"},
        )
        await checkpoint()
    assert [row.args[1]["tool_index"] for row in tools.await_args_list] == [1, 2, 2, 1]
    assert models.await_count == 2
    assert [t["order"] for t in message.details["tools"]] == [1, 2]
    assert all(t["status"] == "SUCCEEDED" for t in message.details["tools"])
    assert all("internal" not in t for t in message.details["tools"])
    assert tools.await_args_list[-1].args[1]["result_summary"]["internal"] == "private"

    second = state.start_call("initial", False)
    await checkpoint()
    assert message.input_tokens is None and message.estimated_cost is None
    second.output.append("B")
    second.output.metadata.update_usage({"input_tokens": 8, "output_tokens": 1})
    second.output.estimated_cost = Decimal("0.2000000002")
    second.status = "SUCCEEDED"
    await checkpoint()
    await message_service.complete(
        None, 1, MessageStatus.COMPLETED, now(), checkpoint.snapshot(), "initial", 3
    )
    assert models.await_count == 4 and tools.await_count == 4
    assert checkpoint.snapshot().content == "AB"
    assert message.estimated_cost == Decimal("0.3000000003")
    assert message.input_tokens == 19 and message.output_tokens == 3
    assert message.details["contextUsage"]["input_tokens"] == 8
    assert [m["textLength"] for m in message.details["modelCalls"]] == [1, 1]
    # 旧记录可能有额外字段，历史接口与流式终态也必须过滤。
    message.details["tools"][0]["internal"] = "private"
    history = message_service.display_message(message, "").tools
    assert history == message_service.terminal_detail(message)["tools"]
    assert history[0]["sections"] == 1 and "internal" not in history[0]


@pytest.mark.asyncio
async def test_failed_write_blocks_next_save_without_advancing_progress(state):
    call = state.start_call("initial", False)
    call.status = "SUCCEEDED"
    save = AsyncMock(side_effect=RuntimeError("failed"))
    checkpoint = ProgressCheckpointer(state, save)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="failed"):
            await checkpoint()
    assert save.await_count == 1
    assert checkpoint.snapshot().model_calls[0]["call_id"] == "initial"
