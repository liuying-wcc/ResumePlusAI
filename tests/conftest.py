from types import SimpleNamespace
from uuid import uuid4

import pytest

from resumeplusai.agent.checkpoint import ProgressCheckpointer
from resumeplusai.agent.loop import AgentLoop
from resumeplusai.agent.state import AgentState
from resumeplusai.agent.tools.executor import ToolExecutor
from resumeplusai.business.registry import build_dependencies, tools_for
from resumeplusai.prompts import final_prompt
from resumeplusai.service.context_service import messages
from resumeplusai.service.streaming import StreamEvents, StreamWriter


@pytest.fixture
def make_runner():
    def build(config, text):
        req = SimpleNamespace(
            userId=1,
            resumeId=1,
            requestId=uuid4(),
            text=text,
        )
        saved = []

        async def save(snapshot):
            saved.append(snapshot)

        state = AgentState(1, 1, messages(req, ()))
        events = StreamEvents(StreamWriter().feed, 1)
        dependencies = build_dependencies(req)
        checkpoint = ProgressCheckpointer(state, save)
        tools = ToolExecutor(
            dependencies, events.tool, checkpoint, tools=tools_for(req)
        )
        runner = AgentLoop(
            config,
            state,
            "first",
            tools,
            checkpoint,
            events,
            lambda: final_prompt(req, dependencies),
        )
        runner.saved = saved
        return runner

    return build
