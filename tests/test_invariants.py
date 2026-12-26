import asyncio
import json

import pytest

from resumeplusai.agent.checkpoint import ProgressCheckpointer
from resumeplusai.agent.messages import MessageHistory, SystemMessage, UserMessage
from resumeplusai.agent.state import AgentState
from resumeplusai.core.contracts import ChatError
from resumeplusai.llm.generation import collect_tool_delta
from resumeplusai.service.streaming import Broadcast, event


@pytest.mark.asyncio
async def test_serial_snapshot():
    state = AgentState(
        1, 2, MessageHistory(SystemMessage("system"), (), UserMessage("private"))
    )
    result = state.start_call("initial", False).output
    entered, release = asyncio.Event(), asyncio.Event()
    writes = []

    async def save(snapshot):
        entered.set()
        await release.wait()
        assert not hasattr(snapshot, "messages")
        assert snapshot.model_calls[0]["result"].content == snapshot.content
        writes.append(snapshot.content)

    checkpoint = ProgressCheckpointer(state, save)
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
    feed = Broadcast()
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
