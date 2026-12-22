import asyncio
import json
from types import SimpleNamespace

import pytest

from resumeplusai.agent.executor import collect_tool_delta
from resumeplusai.agent.ledger import Checkpoints
from resumeplusai.core.contracts import ChatError, ModelResult
from resumeplusai.llm import context
from resumeplusai.service.streaming import Broadcast, event


@pytest.mark.asyncio
async def test_serial_snapshot():
    result = ModelResult(candidate={"private": 1})
    entered, release = asyncio.Event(), asyncio.Event()
    writes = []

    async def save(snapshot):
        entered.set()
        await release.wait()
        assert snapshot.candidate is None
        writes.append(snapshot.content)

    checkpoint = Checkpoints(result, save)
    result.append("a")
    first = asyncio.create_task(checkpoint())
    await entered.wait()
    result.append("b")
    second = asyncio.create_task(checkpoint())
    await asyncio.sleep(0)
    result.append("c")
    release.set()
    await asyncio.gather(first, second)
    assert writes == ["a", "abc"]


@pytest.mark.asyncio
async def test_reconnect():
    feed = Broadcast(lambda: None)
    feed.publish(None, "想💡法", "1", "thinking_delta")
    feed.end_thinking("1", 3)
    feed.publish(None, "答💡案", "1")
    feed.publish(event("done", assistantMessageId="1", secret="never"))
    feed.publish(None)
    frames = [s async for s in feed.subscribe(1, 2)]
    assert "thinking_start" not in "".join(frames)
    assert "never" not in "".join(frames)
    data = [json.loads(s.split("data: ")[1]) for s in frames]
    assert [d["delta"] for d in data if "delta" in d] == ["法", "💡案"]


@pytest.mark.asyncio
async def test_capacity(monkeypatch):
    monkeypatch.setattr(context, "estimate", lambda *_: 0)
    config = SimpleNamespace(code="fake", limit=100, output=5)
    row = SimpleNamespace(
        role="assistant",
        content="history",
        input_tokens=61,
        output_tokens=6,
        reasoning_tokens=2,
        context_usage=None,
    )
    assert (await context.usage(config, [row], "ask")).allowed
    row.input_tokens += 1
    with pytest.raises(ChatError) as err:
        await context.usage(config, [row], "ask")
    assert err.value.code == "CONTEXT_LIMIT"


@pytest.mark.parametrize(
    "bad",
    [
        {"index": -1},
        {"index": False},
        {"id": "x" * 256},
        {"function": {"arguments": []}},
        None,
    ],
)
def test_bad_stream(bad):
    with pytest.raises(ChatError) as err:
        collect_tool_delta({}, bad)
    assert err.value.code == "TOOL_ARGUMENT"
