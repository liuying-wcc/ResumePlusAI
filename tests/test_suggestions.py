import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from resumeplusai.business.resume.client import ResumeClient
from resumeplusai.business.resume.editor import InvalidEdit, plan_edit
from resumeplusai.business.resume.operations import EditResumeArgs
from resumeplusai.business.resume.schemas import ReadResumeSectionArgs
from resumeplusai.business.resume.workspace import ResumeWorkspace
from resumeplusai.core.contracts import ChatError
from resumeplusai.infrastructure.java_client import JavaRejected
from resumeplusai.schema.dto import ModuleReference
from resumeplusai.service.streaming import StreamWriter


@pytest.mark.asyncio
async def test_disconnect_does_not_cancel_execution():
    writer = StreamWriter()
    resume = asyncio.Event()

    async def operation():
        writer.feed.publish(None, "前文", "1")
        await resume.wait()
        writer.feed.publish(None, "后文", "1")
        await writer.done({}, 100, 4)

    first = writer.stream(operation)
    assert "前文" in await anext(first)
    await first.aclose()
    resume.set()
    replay = "".join([item async for item in writer.feed.subscribe(2)])
    assert "前文" not in replay and "后文" in replay and "event: done" in replay


@pytest.mark.asyncio
async def test_quotes_do_not_expose_ids_or_allow_previous_turn_targets(monkeypatch):
    refs = [
        ModuleReference(source="RESUME", id="9876543210"),
        ModuleReference(source="SUGGESTION", id="9234567890"),
    ]
    row = {
        "contentId": refs[0].id,
        "type": "PROJECT",
        "data": {"items": [{"name": "原文", "private": "hidden"}]},
    }
    quote = {
        **row,
        "source": "SUGGESTION",
        "operation": "UPDATE",
        "data": {"items": [{"name": "建议"}]},
    }
    binding = {
        "references": [{**row, "source": "RESUME"}, quote],
        "available": [{"type": "PROJECT", "id": refs[1].id, "operation": "UPDATE"}],
    }
    post = AsyncMock(
        side_effect=[binding, {"sections": [row]}, quote, binding, {"sections": [row]}]
    )
    monkeypatch.setattr("resumeplusai.business.resume.client._post", post)
    workspace = ResumeWorkspace(ResumeClient(1, 2, uuid4()))
    text, labels = await workspace.bind(12, refs)
    assert labels == ["简历正文 · 项目经历", "AI 建议 · 项目经历"]
    assert "原文" in text and "建议" in text and "hidden" not in text
    assert all(ref.id not in text for ref in refs)
    alias = next(iter(workspace.available))
    result = await workspace.read(
        asyncio.Semaphore(1), ReadResumeSectionArgs(target=alias)
    )
    assert not result.sections
    assert result.suggestion["内容"]["items"] == [{"itemIndex": 1, "name": "建议"}]
    assert result.suggestion["对应正文模块"] == "project"
    assert all(ref.id not in result.model_dump_json() for ref in refs)
    old = next(iter(workspace.snapshot.entries))
    other = ResumeWorkspace(ResumeClient(1, 2, uuid4()))
    await other.bind(12, refs)
    assert old not in other.snapshot.entries
    stale = await other.read(asyncio.Semaphore(1), ReadResumeSectionArgs(target=alias))
    assert not stale.suggestion and not stale.sections
    with pytest.raises(InvalidEdit):
        plan_edit(
            other.snapshot,
            EditResumeArgs(changes=[{"operation": "delete_entry", "target": old}]),
        )


@pytest.mark.asyncio
async def test_suggestion_without_explicit_quote_matches_same_title_by_id(monkeypatch):
    rows = [
        {"contentId": str(i), "type": "CUSTOM", "data": {"title": "作品"}}
        for i in (1, 2)
    ]
    card = {"type": "CUSTOM", "id": "3", "operation": "UPDATE"}
    binding = {"references": [], "available": [card]}
    quote = {**rows[1], "source": "SUGGESTION", "operation": "UPDATE"}
    post = AsyncMock(side_effect=[binding, quote, {"sections": rows}])
    monkeypatch.setattr("resumeplusai.business.resume.client._post", post)
    workspace = ResumeWorkspace(ResumeClient(1, 2, uuid4()))
    await workspace.bind(12, [])
    alias = next(iter(workspace.available))
    with pytest.raises(ValidationError):
        ReadResumeSectionArgs(target=alias, sectionTitle="作品")
    result = await workspace.read(
        asyncio.Semaphore(1), ReadResumeSectionArgs(target=alias)
    )
    assert post.await_args_list[1].args[0] == "tools/read-resume?suggestionId=3"
    assert result.suggestion["对应正文模块"] == list(workspace.snapshot.sections)[1]


@pytest.mark.asyncio
async def test_order_note_visible_in_both_reference_paths(monkeypatch):
    note = "建议顺序：教育经历 → 项目经历"
    card = {"type": "ORDER", "operation": "REORDER"}
    quote = {**card, "source": "SUGGESTION", "contentId": "", "data": {}, "note": note}
    binding = {"references": [quote], "available": [{**card, "id": "3"}]}
    post = AsyncMock(side_effect=[binding, quote])
    monkeypatch.setattr("resumeplusai.business.resume.client._post", post)
    workspace = ResumeWorkspace(ResumeClient(1, 2, uuid4()))
    text, labels = await workspace.bind(
        12, [ModuleReference(source="SUGGESTION", id="3")]
    )
    assert note in text and labels == ["AI 建议 · 模块排序"]
    alias = next(iter(workspace.available))
    result = await workspace.read(
        asyncio.Semaphore(1), ReadResumeSectionArgs(target=alias)
    )
    assert result.suggestion["说明"] == note and not result.sections
    assert "对应正文模块" not in result.suggestion


@pytest.mark.asyncio
async def test_missing_reference_is_rejected_before_reading_resume(monkeypatch):
    post = AsyncMock(side_effect=JavaRejected(404, "NOT_FOUND"))
    monkeypatch.setattr("resumeplusai.business.resume.client._post", post)
    workspace = ResumeWorkspace(ResumeClient(1, 2, uuid4()))
    with pytest.raises(ChatError) as error:
        await workspace.bind(12, [ModuleReference(source="SUGGESTION", id="42")])
    assert error.value.code == "INVALID_REFERENCE"
    post.assert_awaited_once()
