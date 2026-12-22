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

from resumeplusai.agent.tools.handlers import resume
from resumeplusai.core.settings import settings
from resumeplusai.llm import client
from resumeplusai.schema.dto import ChatRequest, Query
from resumeplusai.schema.model import Base
from resumeplusai.service import chat_service, conversation_service, run_service

pytestmark = pytest.mark.skipif(
    os.getenv("AI_TEST_MYSQL") != "1",
    reason="requires local MySQL 8.0 and backend schema snapshot",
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
    snapshot = (
        Path(__file__).resolve().parents[2]
        / "ResumePlus/docs/assets/architecture/database-schema.json"
    )
    async with engine.begin() as conn:
        sql = conn.exec_driver_sql
        await conn.run_sync(Base.metadata.create_all)
        await sql(
            "CREATE TABLE resume(id bigint primary key,user_id bigint,is_deleted int,ai_version_seq int,update_time datetime)"
        )
        await sql("INSERT INTO resume VALUES(1,1,0,0,NOW())")
        await sql(
            "ALTER TABLE ai_chat_run ADD active_uid bigint GENERATED ALWAYS AS (IF(status IN ('PREPARING','RUNNING'),user_id,NULL)) STORED, ADD UNIQUE(active_uid), ADD UNIQUE(user_id,client_message_id), ADD UNIQUE(request_id)"
        )
        for t in json.loads(snapshot.read_text(encoding="utf8"))["tables"]:
            if t["name"] not in ("ai_model_call", "ai_tool_call"):
                continue
            fields = []
            for c in t["columns"]:
                col = f"`{c['COLUMN_NAME']}` {c['COLUMN_TYPE']}"
                if c["IS_NULLABLE"] == "NO":
                    col += " NOT NULL"
                if c["EXTRA"] == "auto_increment":
                    col += " AUTO_INCREMENT"
                fields.append(col)
            indexes = {}
            for idx in t["indexes"]:
                if not idx["Non_unique"]:
                    indexes.setdefault(idx["Key_name"], []).append(idx["Column_name"])
            fields.extend(
                "UNIQUE (" + ",".join(names) + ")" for names in indexes.values()
            )
            await sql(f"CREATE TABLE {t['name']} (" + ",".join(fields) + ")")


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
            baseHash="a" * 64,
            modelCode="DS_V41_FLASH",
            text="edit",
        )
        actions = [
            ("read_resume", {}),
            (
                "edit_resume",
                {
                    "changes": [
                        {
                            "operation": "update_project",
                            "target": "project_1",
                            "data": {"description": "b"},
                        }
                    ]
                },
            ),
        ]

        actions.append(
            (
                "edit_resume",
                {
                    "changes": [
                        {
                            "operation": "update_project",
                            "target": "project_1",
                            "data": {"role": "负责人"},
                        }
                    ]
                },
            )
        )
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
            if actions:
                name, args = actions.pop(0)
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
                response["document"] = {"content": [item]}
                if "role" not in fields:
                    response["original"] = {"content": [{"description": "a"}]}
            return response

        monkeypatch.setattr(resume, "request", backend)

        async def send():
            return "".join([e async for e in chat_service.stream_chat(req, None)])

        from sqlalchemy.exc import OperationalError

        finish = run_service.finish

        async def lost_ack(*args):
            await finish(*args)
            raise OperationalError("commit", {}, RuntimeError("ack lost"))

        monkeypatch.setattr(run_service, "finish", lost_ack)
        result = await send()
        monkeypatch.setattr(run_service, "finish", finish)
        assert "event: done" in result and "event: resume_version" in result, result
        assert "DUPLICATE" in await send()
        async with engine.connect() as conn:
            for table, count in [
                ("ai_model_call", 4 + int(repair)),
                ("ai_tool_call", 3 + int(repair)),
                ("resume_version", 2),
            ]:
                assert (
                    await conn.exec_driver_sql(f"SELECT count(*) FROM {table}")
                ).scalar() == count

            docs = (
                (
                    await conn.exec_driver_sql(
                        "SELECT document_json FROM resume_version ORDER BY version_no"
                    )
                )
                .scalars()
                .all()
            )
            assert [json.loads(d)["content"][0] for d in docs] == [
                {"description": "a"},
                {"description": "<p>b</p>", "role": "负责人"},
            ]
            if repair:
                row = (
                    await conn.exec_driver_sql(
                        "SELECT arguments,result FROM ai_tool_call WHERE error_code='INVALID_ARGUMENT'"
                    )
                ).one()
                assert "private-invalid-argument" not in str(row)
                assert "INVALID_ARGUMENT" in str(row)
                assert "private-invalid-argument" not in result

        async def query(action):
            return await conversation_service.handle(
                Query(userId=1, resumeId=1, id=1, action=action, title="new")
            )

        assert len((await query("messages")).items) == 2
        assert (await query("list"))["items"][0]["pendingVersions"] == 1
        for action in ("detail", "rename", "touch"):
            await query(action)
        entered = asyncio.Event()

        async def blocked(sdk, config, messages, tools, meta):
            yield {"content": "partial"}, False
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(client, "stream", blocked)
        req.requestId = uuid4()
        req.clientMessageId = "second"
        req.conversationId = 1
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
        await query("delete")
        assert not (await query("list"))["items"]
    finally:
        try:
            async with engine.connect() as conn:
                await conn.exec_driver_sql("SHUTDOWN")
                await conn.invalidate()
        finally:
            await engine.dispose()
