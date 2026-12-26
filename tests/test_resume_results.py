import json

import pytest
from pydantic import ValidationError

from resumeplusai.agent.tools.serializer import serialize
from resumeplusai.business.resume.reader import read
from resumeplusai.business.resume.references import Snapshot
from resumeplusai.business.resume.responses import (
    ReadResumeResponse,
    SubmitResumeResponse,
)
from resumeplusai.business.resume.results import EditResumeResult, ReadResumeResult
from resumeplusai.business.resume.schemas import ReadResumeSectionArgs


def snapshot(**sections):
    result = ReadResumeResponse(
        sections=[
            {"type": kind, "contentId": f"internal-{i}", "data": data}
            for i, (kind, data) in enumerate(sections.items())
        ]
    )
    return Snapshot.from_rows(result.rows())


def test_read_projection_uses_only_visible_fields_and_preserves_falsey_values():
    state = snapshot(
        BASIC={"intent": {"position": "研发", "private": "secret"}},
        WORK={"items": [{"current": False, "position": "开发"}, {"current": "false"}]},
        SKILL={"items": [{"level": 0, "content": ""}]},
        PROJECT={
            "items": [{"name": "a", "highlights": [], "id": "secret"}, {"name": "b"}]
        },
        EDU={"items": [{"studyType": "全日制"}]},
        HONORS={"content": "<p>第一名</p>"},
        CUSTOM={"title": "优势", "content": "<strong>专业</strong>"},
    )
    data, content = serialize(read(state))
    assert "secret" not in content and "internal-" not in content
    basic, work, skill, project, edu, honors, custom = data["sections"]
    assert basic["position"] == "研发"
    assert all(item["current"] is False for item in work["items"])
    assert skill["items"][0]["level"] == 0 and skill["items"][0]["content"] == ""
    assert project["items"][0]["highlights"] == []
    assert edu["items"][0]["studyType"] == "全日制"
    assert honors["content"] == "第一名" and custom["content"] == "**专业**"
    schema = json.loads(content)["schema"]
    assert schema["sections[PROJECT]"]["items[]"]["name"] == "项目名称"
    assert content.count("项目名称") == 1
    assert (
        schema["sections[BASIC]"]["position"]
        != schema["sections[WORK]"]["items[]"]["position"]
    )


def test_read_selected_fields_and_references():
    state = snapshot(
        PROJECT={"items": [{"name": "other"}, {"name": "selected"}]},
        CUSTOM={"title": "优势"},
    )
    selected = read(state, ReadResumeSectionArgs(target="project_2"))
    assert selected.sections[0].items[0].itemIndex == 2
    assert "other" not in selected.model_dump_json()
    assert not read(
        state, ReadResumeSectionArgs(target="project_2", itemIndex=1)
    ).sections
    assert (
        read(state, ReadResumeSectionArgs(sectionTitle="优势")).sections[0].ref
        == "custom_1"
    )


def test_invalid_response_cannot_expose_private_document():
    with pytest.raises(ValidationError):
        SubmitResumeResponse(document={"content": []})
    with pytest.raises(ValidationError):
        SubmitResumeResponse(unchanged=True, document={}, sections=[])
    with pytest.raises(ValidationError):
        EditResumeResult(suggestionCount=1, unchanged=True)
    with pytest.raises(ValidationError):
        ReadResumeResponse(
            sections=[
                {"type": "PROJECT", "contentId": "1", "data": {"items": ["malformed"]}}
            ]
        )
    with pytest.raises(ValidationError):
        ReadResumeResult(
            sections=[
                {"type": "PROJECT", "ref": "project", "items": [], "contentId": "1"}
            ]
        )


@pytest.mark.parametrize(
    "model",
    [ReadResumeResult, EditResumeResult, ReadResumeResponse, SubmitResumeResponse],
)
def test_field_descriptions(model):
    schema = model.model_json_schema()
    for definition in [schema, *schema.get("$defs", {}).values()]:
        for prop in definition.get("properties", {}).values():
            assert prop["description"].strip()
