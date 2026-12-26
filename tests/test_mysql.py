"""Opt-in integration test using a disposable local MySQL 8.0 process."""

import asyncio
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from resumeplusai.business.resume import client as resume
from resumeplusai.core.settings import settings
from resumeplusai.llm import client
from resumeplusai.schema.dto import ChatRequest, Query
from resumeplusai.schema.model import Base
from resumeplusai.service import chat_service, conversation_service, run_service

pytestmark = pytest.mark.skipif(
    os.getenv("AI_TEST_MYSQL") != "1",
    reason="requires local MySQL 8.0",
)


@pytest.fixture
def database():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        args = [
            shutil.which("mysqld"),
            "--no-defaults",
            "--datadir=" + str(root / "data"),
            "--mysqlx=OFF",
            "--skip-log-bin",
            "--secure-file-priv=NULL",
        ]
        subprocess.run(
            args + ["--initialize-insecure"], check=True, cwd=root, timeout=60
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        pw = secrets.token_hex(18)
        init = root / "init.sql"
        init.write_text(
            f"ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY '{pw}';\nCREATE DATABASE agent_test;\n"
        )
        process = subprocess.Popen(
            args
            + [
                "--standalone",
                "--bind-address=127.0.0.1",
                f"--port={port}",
                "--init-file=" + str(init),
                "--console",
            ],
            cwd=root,
        )
        try:
            yield f"mysql+asyncmy://root:{pw}@127.0.0.1:{port}/agent_test"
        finally:
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
            process.wait(timeout=20)


async def prepare(engine):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", [False, True])
async def test_edit_and_history(database, monkeypatch, repair):
    engine = create_async_engine(database, isolation_level="READ COMMITTED")
    try:
        for _ in range(100):
            try:
                async with engine.connect():
                    break
            except Exception:  # noqa: BLE001  隔离实例启动期间驱动可能抛出不同连接异常
                await asyncio.sleep(0.2)
        await prepare(engine)
        session = async_sessionmaker(engine, expire_on_commit=False)
        for service in (chat_service, conversation_service, run_service):
            monkeypatch.setattr(service, "Session", session)
        monkeypatch.setattr(settings, "deepseek_api_key", SecretStr("fake"))
        monkeypatch.setattr(settings, "deepseek_enabled", True)
        req = ChatRequest(
            userId=1,
            resumeId=1,
            requestId=uuid4(),
            clientMessageId="abc",
            modelCode="DS_V41_FLASH",
            text="edit",
            references=[{"source": "RESUME", "id": "1"}],
        )
        actions = [
            ("read_resume", {}),
            ("edit_resume", {"description": "b"}),
            ("edit_resume", {"role": "负责人"}),
        ]
        if repair:
            actions.insert(
                1,
                (
                    "edit_resume",
                    {"changes": [{"itemIndex": "private-invalid-argument"}]},
                ),
            )

        async def stream(sdk, config, messages, tools, meta):
            async with engine.connect() as conn:
                assert (
                    await conn.exec_driver_sql(
                        "SELECT count(*) FROM ai_model_call WHERE status='RUNNING'"
                    )
                ).scalar() == 1
            assert "本轮测试材料" in messages[1]["content"]
            if actions:
                name, args = actions.pop(0)
                if name == "edit_resume" and "changes" not in args:
                    # 模型仅能从本轮工具回执获得编辑目标。
                    read = next(m for m in messages if m["role"] == "tool")
                    item = json.loads(read["content"])["data"]["sections"][0]["items"][
                        0
                    ]
                    args = {
                        "changes": [
                            {
                                "operation": "update_project",
                                "target": item["ref"],
                                "data": args,
                            }
                        ]
                    }
                meta.finish_reason = "tool_calls"
                yield (
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"{name}_{len(actions)}",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ]
                    },
                    False,
                )
            else:
                assert tools
                meta.finish_reason = "stop"
                yield {"content": "ok"}, False

        monkeypatch.setattr(client, "stream", stream)

        async def backend(client, method, path, **kwargs):
            if path == "tools/bind-conversation":
                if not kwargs["json"]["references"]:
                    return {"references": [], "available": []}
                return {
                    "references": [
                        {
                            "source": "RESUME",
                            "contentId": "1",
                            "type": "PROJECT",
                            "data": {"items": [{"name": "本轮测试材料"}]},
                        }
                    ],
                    "available": [],
                }

            item = {"description": "a"}
            response = {
                "sections": [
                    {"contentId": "1", "type": "PROJECT", "data": {"items": [item]}}
                ]
            }
            if path == "tools/submit-resume-patch":
                fields = kwargs["json"]["patch"]["sections"][0]["entries"][0]["fields"]
                assert fields["description"] == "<p>b</p>"
                item.update(fields)
                response["suggestionCount"] = 1
            return response

        monkeypatch.setattr(resume, "request", backend)

        async def send():
            return "".join([e async for e in chat_service.stream_chat(req, None)])

        from sqlalchemy.exc import OperationalError

        finish = run_service.finish

        async def lost_ack(*args):
            await finish(*args)
            raise OperationalError("commit", {}, RuntimeError("ack lost"))

        if repair:
            monkeypatch.setattr(run_service, "finish", lost_ack)
        result = await send()
        monkeypatch.setattr(run_service, "finish", finish)
        assert "event: done" in result, result
        done = json.loads(result.split("event: done\ndata: ", 1)[1].split("\n\n", 1)[0])
        assert done["estimated"] is True
        assert "DUPLICATE" in await send()
        async with engine.connect() as conn:
            for table, count in [
                ("ai_model_call", 4 + int(repair)),
                ("ai_tool_call", 3 + int(repair)),
                ("ai_run", 1),
            ]:
                assert (
                    await conn.exec_driver_sql(f"SELECT count(*) FROM {table}")
                ).scalar() == count

            rows = (
                await conn.exec_driver_sql(
                    "SELECT id,role FROM ai_message ORDER BY seq_no"
                )
            ).all()
            assert [r.role for r in rows] == [
                "system",
                "user",
                *(["assistant", "tool"] * (3 + int(repair))),
                "assistant",
            ]
            inputs = (
                await conn.exec_driver_sql(
                    "SELECT JSON_EXTRACT(detail,'$.inputs') FROM ai_model_call ORDER BY call_no DESC LIMIT 1"
                )
            ).scalar()
            assert json.loads(inputs) == [str(r.id) for r in rows[:-1]]
            if repair:
                row = (
                    await conn.exec_driver_sql(
                        "SELECT t.arguments,m.content FROM ai_tool_call t JOIN ai_message m ON t.result_message_id=m.id WHERE t.error_code='INVALID_ARGUMENT'"
                    )
                ).one()
                assert "private-invalid-argument" not in str(row)
                assert "INVALID_ARGUMENT" in str(row)
                assert "private-invalid-argument" not in result

        async def query(action):
            return await conversation_service.handle(
                Query(
                    userId=1,
                    resumeId=1,
                    conversationIds=[1],
                    id=1,
                    action=action,
                    title="new",
                )
            )

        history = (await query("messages")).items
        assert history[0].references == ["简历正文 · 项目经历"]
        assert len(history) == 2
        assert done["tools"] == history[-1].tools
        assert [t["order"] for t in done["tools"]] == list(range(1, 4 + int(repair)))
        usage = (await query("detail"))["usage"]
        assert (done["contextTokens"], done["contextLimit"]) == (
            usage.tokens,
            usage.limit,
        )
        assert (await query("list"))["items"][0]["running"] is False
        for action in ("rename", "touch"):
            await query(action)
        entered = asyncio.Event()

        sent = []

        async def blocked(sdk, config, messages, tools, meta):
            sent.extend(messages)
            yield {"content": "partial"}, False
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(client, "stream", blocked)
        req.requestId = uuid4()
        req.clientMessageId = "second"
        req.conversationId = 1
        req.references = []
        task = asyncio.create_task(send())
        await asyncio.wait_for(entered.wait(), 10)
        from resumeplusai.schema.dto import AttachQuery

        assert (
            await chat_service.attach(
                str(req.requestId), AttachQuery(userId=2, resumeId=1, conversationId=1)
            )
            is None
        )
        assert await chat_service.stop(1, str(req.requestId)) == "CANCELLED"
        assert "CANCELLED" in await task
        assert (await query("messages")).items[-1].text == "partial"
        assert [m["role"] for m in sent] == [*(r.role for r in rows), "user"]
        assert "当时引用了简历正文 · 项目经历" in sent[1]["content"]
        assert "本轮测试材料" not in str(sent)
        for i, m in enumerate(sent):
            if m["role"] == "tool":
                assert m["tool_call_id"] == sent[i - 1]["tool_calls"][0]["id"]
        from resumeplusai.mapper import message_mapper

        async with session() as db:
            history = await message_mapper.history(db, 1)
        assert history[-2].content == "partial"
        assert "取消" in history[-1].content
        await query("delete")
        async with engine.connect() as conn:
            for table, cond in (
                ("ai_message", "1=1"),
                ("ai_model_call", "detail IS NOT NULL"),
                ("ai_tool_call", "arguments IS NOT NULL OR result_summary IS NOT NULL"),
                ("ai_run", "run_config IS NOT NULL"),
            ):
                assert not (
                    await conn.exec_driver_sql(
                        f"SELECT count(*) FROM {table} WHERE {cond}"
                    )
                ).scalar()
        assert not (await query("list"))["items"]
        # 独立任务不读取聊天上下文，与同账号聊天共用数据库互斥。
        from resumeplusai.schema.dto import RunRequest
        from resumeplusai.service.model_service import get_config
        from resumeplusai.service.stored_run import run_task

        async def task_stream(sdk, config, messages, tools, meta):
            assert not tools
            assert [m["content"] for m in messages] == ["task prompt", "task input"]
            busy = req.model_copy(
                update={
                    "requestId": uuid4(),
                    "clientMessageId": "busy",
                    "conversationId": None,
                }
            )
            assert "BUSY" in "".join([s async for s in chat_service.stream_chat(busy)])
            meta.finish_reason = "stop"
            yield {"content": "task done"}, False

        monkeypatch.setattr(client, "stream", task_stream)
        task_req = RunRequest(
            userId=1,
            requestId=uuid4(),
            clientMessageId="task",
            modelCode=req.modelCode,
            text="task input",
        )
        result = await run_task(
            task_req, get_config(req.modelCode, settings), prompt="task prompt"
        )
        assert result.output == "task done", result.error
        async with engine.connect() as conn:
            assert (
                await conn.exec_driver_sql(
                    "SELECT content FROM ai_message WHERE conversation_id IS NULL ORDER BY seq_no"
                )
            ).scalars().all() == ["task prompt", "task input", "task done"]
    finally:
        try:
            async with engine.connect() as conn:
                await conn.exec_driver_sql("SHUTDOWN")
                await conn.invalidate()
        finally:
            await engine.dispose()
