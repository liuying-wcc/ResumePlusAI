import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel, Field

from resumeplusai.agent.tools.context import ToolContext
from resumeplusai.agent.tools.executor import ToolExecutor
from resumeplusai.agent.tools.registry import ToolRegistry, parse_calls
from resumeplusai.core.contracts import ChatError


class Reading(BaseModel):
    value: int = Field(description="读数")


def requests(tools, *rows):
    # 分片的首次到达顺序不保证与模型分配的 index 一致。
    return parse_calls(
        {
            i: {"id": f"p{i}", "name": name, "args": json.dumps(args)}
            for i, (name, args) in reversed(list(enumerate(rows)))
        },
        tools=tools,
    )


@pytest.mark.asyncio
async def test_parallel_completions_keep_model_order_and_emit_one_copy():
    tools = ToolRegistry()
    release = asyncio.Event()
    events = []
    invocations = []

    @tools.tool(
        read_only=True, parallel=True, summary=lambda result: {"count": result.value}
    )
    async def read(ctx: ToolContext, n: int) -> Reading:
        """查询读数。"""
        invocations.append(n)
        if n == 1:
            await asyncio.wait_for(release.wait(), timeout=1)
        else:
            release.set()
        return Reading(value=n)

    def publish(kind, **summary):
        events.append((kind, summary["order"]))

    records = []
    commits = []

    async def save():
        commits.append([r.status for r in records])

    executor = ToolExecutor({}, publish, save, tools=tools)
    batch = requests(tools, ("read", {"n": 1}), ("read", {"n": 2}), ("read", {"n": 1}))
    outcomes = await executor.execute(batch, "c1", 1, records)
    assert events.index(("tool_end", 2)) < events.index(("tool_end", 1))
    assert any(entry[:2] == ["RUNNING", "SUCCEEDED"] for entry in commits)
    assert [o.tool_call_id for o in outcomes] == ["p0", "p1", "p2"]
    assert sorted(invocations) == [1, 2]
    assert [o.data for o in outcomes[:2]] == [{"value": 1}, {"value": 2}]
    receipt = json.loads(outcomes[2].content)["data"]
    assert receipt["error"] == {"code": "DUPLICATE_REQUEST", "sameAs": "p0"}
    assert "value" not in receipt
    assert records[0].result_summary["count"] == 1
    await executor.execute(batch[:1], "c2", 2, records)
    assert invocations.count(1) == 2  # 不跨批次保留或复用返回值。
    assert records[-1].to_record()["tool_index"] == 4
    assert records[-1].tool_call_id != records[0].tool_call_id


@pytest.mark.asyncio
async def test_serial_writes_separate_reads_and_wait_for_each_checkpoint():
    tools = ToolRegistry()
    value = 0
    events, records, commits = [], [], []

    @tools.tool(read_only=True, parallel=True)
    async def read(ctx: ToolContext) -> Reading:
        """读取当前值。"""
        return Reading(value=value)

    @tools.tool
    async def increment(ctx: ToolContext) -> Reading:
        """增加当前值。"""
        nonlocal value
        value += 1
        return Reading(value=value)

    async def save():
        commits.append([c.status for c in records])

    def publish(kind, **summary):
        events.append((kind, summary["order"]))

    batch = requests(tools, ("read", {}), ("increment", {}), ("read", {}))
    executor = ToolExecutor({}, publish, save, tools=tools)
    outcomes = await executor.execute(batch, "c", 1, records)
    assert [o.data["value"] for o in outcomes] == [0, 1, 1]
    assert events == [
        (kind, n) for n in (1, 2, 3) for kind in ("tool_start", "tool_end")
    ]
    assert ["SUCCEEDED", "RUNNING"] in commits
    assert commits[-1] == ["SUCCEEDED"] * 3

    # 无法提交写入前的检查点时，业务函数不得执行。
    executor = ToolExecutor(
        {}, Mock(), AsyncMock(side_effect=RuntimeError), tools=tools
    )
    with pytest.raises(RuntimeError):
        await executor.execute(batch[1:], "other", 2, [])
    assert value == 1


@pytest.mark.asyncio
async def test_scoped_registry_rejects_entire_batch_before_invocation():
    tools = ToolRegistry()
    invoked = []

    @tools.tool
    async def restricted(ctx: ToolContext) -> Reading:
        """受限操作。"""
        invoked.append("restricted")
        return Reading(value=1)

    @tools.tool
    async def other(ctx: ToolContext) -> Reading:
        """另一操作。"""
        invoked.append("other")
        return Reading(value=2)

    scope = tools.scoped(["other"])
    assert tools.scoped([]).schemas() == []
    assert [s["function"]["name"] for s in scope.schemas()] == ["other"]
    executor = ToolExecutor({}, Mock(), AsyncMock(), tools=scope)
    batch = requests(scope, ("other", {}), ("restricted", {}))
    results = await executor.execute(batch, "c", 1, [])
    assert [o.error_code for o in results] == ["BATCH_REJECTED", "UNKNOWN_TOOL"]
    assert not invoked


@pytest.mark.asyncio
async def test_cancellation_keeps_started_calls_and_does_not_dispatch_next_write():
    tools = ToolRegistry()
    started = asyncio.Event()

    @tools.tool
    async def write(ctx: ToolContext) -> Reading:
        """模拟在途写入。"""
        started.set()
        await asyncio.Event().wait()

    records = []
    publish = Mock()
    executor = ToolExecutor({}, publish, AsyncMock(), tools=tools)
    batch = requests(tools, ("write", {}), ("write", {}))
    task = asyncio.create_task(executor.execute(batch, "c", 1, records))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [r.status for r in records] == ["CANCELLED"]
    assert [event.args[0] for event in publish.call_args_list] == [
        "tool_start",
        "tool_cancelled",
    ]


@pytest.mark.asyncio
async def test_timeout_keeps_audit_without_private_exception():
    tools = ToolRegistry()

    @tools.tool
    async def write(ctx: ToolContext) -> Reading:
        """模拟在途写入。"""
        raise TimeoutError("private")

    records = []
    with pytest.raises(ChatError) as err:
        await ToolExecutor({}, Mock(), AsyncMock(), tools=tools).execute(
            requests(tools, ("write", {})), "c", 1, records
        )
    assert err.value.code == "TOOL_TIMED_OUT"
    assert "private" not in str(err.value)
    assert [r.status for r in records] == ["TIMED_OUT"]


@pytest.mark.asyncio
async def test_serial_correction_skips_all_remaining_writes_with_receipts():
    from resumeplusai.agent.tools.context import Correction

    tools = ToolRegistry()
    invoked = []

    @tools.tool
    async def write(ctx: ToolContext, n: int) -> Reading | Correction:
        """写入。"""
        invoked.append(n)
        if n == 2:
            return Correction.for_error("INVALID_NUMBER", "调整数字")
        return Reading(value=n)

    records = []
    executor = ToolExecutor({}, Mock(), AsyncMock(), tools=tools)
    batch = requests(tools, *(("write", {"n": n}) for n in range(1, 5)))
    outputs = await executor.execute(batch, "c", 1, records)
    assert invoked == [1, 2]
    assert [o.status for o in outputs] == ["SUCCEEDED", "FAILED", "SKIPPED", "SKIPPED"]
    assert [o.tool_call_id for o in outputs] == ["p0", "p1", "p2", "p3"]
    assert all("PREVIOUS_TOOL_FAILED" in o.content for o in outputs[2:])
    assert [c.to_record()["content"] for c in records] == [o.content for o in outputs]


@pytest.mark.asyncio
async def test_parallelism_is_bounded_even_if_tool_does_not_use_context_semaphore():
    tools = ToolRegistry()
    active = peak = 0

    @tools.tool(read_only=True, parallel=True)
    async def read(ctx: ToolContext, n: int) -> Reading:
        """读取。"""
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return Reading(value=n)

    batch = requests(tools, *(("read", {"n": n}) for n in range(7)))
    executor = ToolExecutor({}, Mock(), AsyncMock(), tools=tools, max_parallel=2)
    outputs = await executor.execute(batch, "c", 1, [])
    assert peak == 2 and len(outputs) == 7
