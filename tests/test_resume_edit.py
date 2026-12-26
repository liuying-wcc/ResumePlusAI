from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from resumeplusai.agent.tools.registry import registry
from resumeplusai.business.registry import discover_tools
from resumeplusai.business.resume.editor import InvalidEdit, build_patch, plan_edit
from resumeplusai.business.resume.operations import EditResumeArgs
from resumeplusai.business.resume.reader import read
from resumeplusai.business.resume.references import Snapshot
from resumeplusai.business.resume.rich_text import html, markdown
from resumeplusai.business.resume.schemas import ReadResumeSectionArgs
from resumeplusai.llm.schema_adapter import adapt_tools


def snapshot():
    return Snapshot.from_rows(
        [
            {
                "contentId": "923456789",
                "type": "PROJECT",
                "data": {
                    "items": [
                        {
                            "name": "项目",
                            "description": "<p><strong>背景：</strong>正文</p>",
                        },
                        {},
                        {},
                    ]
                },
            },
            {
                "contentId": "22",
                "type": "CUSTOM",
                "data": {"title": "优势", "content": "<p>业务</p>"},
            },
        ]
    )


def patch(s, *changes):
    return build_patch(s, EditResumeArgs(changes=list(changes)))[0]


def test_semantic_input_and_scoped_access():
    s = snapshot()
    result = read(s, ReadResumeSectionArgs(sectionType="PROJECT", itemIndex=1))
    assert "project_1" in str(result) and "**背景：**正文" in str(result)
    assert "923456789" not in str(result) and "优势" not in str(result)
    for target in ["custom_1", "project"]:
        assert patch(s, {"operation": "delete_section", "target": target})["deleted"]
    for target in ["project_2", "project_9", "custom_9"]:
        with pytest.raises(InvalidEdit):
            patch(s, {"operation": "delete_section", "target": target})


def test_working_copy_tracks_original_sources_after_insert_and_partial_reorder():
    s = snapshot()
    first = plan_edit(
        s,
        EditResumeArgs(
            changes=[
                {"operation": "add_project", "index": 2, "data": {"name": "新项目"}},
                {
                    "operation": "reorder_entries",
                    "target": "project",
                    "order": ["project_3", "project_1"],
                },
            ]
        ),
    )
    assert [row["source"] for row in first.patch["sections"][0]["entries"]] == [
        3,
        None,
        2,
        1,
    ]
    edited = first.commit(
        [
            {
                **s.original[0],
                "data": {
                    "items": [{}, {"name": "新项目"}, {}, s.entries["project_1"][2]]
                },
            },
            s.original[1],
        ]
    )
    assert edited.entries["project_4"][1] == 2
    assert edited.entries["project_1"][1] == 4
    result = patch(
        edited,
        {
            "operation": "update_project",
            "target": "project_4",
            "data": {"role": "负责人"},
        },
    )
    assert result["sections"][0]["entries"][1] == {
        "source": None,
        "fields": {"name": "新项目", "role": "负责人"},
    }
    assert len(s.entries) == 3
    assert edited.layout.entries["project"]["project_4"]["fields"] == {"name": "新项目"}


def test_restore_original_and_keep_retired_refs():
    s = snapshot()
    added = plan_edit(
        s,
        EditResumeArgs(
            changes=[
                {
                    "operation": "add_section",
                    "index": 1,
                    "data": {"type": "CUSTOM", "title": "新模块"},
                }
            ]
        ),
    )
    current = added.commit(
        [
            {"contentId": "-123", "type": "CUSTOM", "data": {"title": "新模块"}},
            *s.original,
        ]
    )
    assert list(current.sections) == ["custom_2", "project", "custom_1"]
    undo = plan_edit(
        current,
        EditResumeArgs(changes=[{"operation": "delete_section", "target": "custom_2"}]),
    )
    assert undo.patch["deleted"] == []
    restored = undo.commit(None)
    assert restored.sections == s.sections
    assert not restored.layout.actions
    next_edit = plan_edit(
        restored,
        EditResumeArgs(
            changes=[
                {
                    "operation": "add_section",
                    "data": {"type": "CUSTOM", "title": "其他"},
                }
            ]
        ),
    )
    assert "custom_3" in next_edit.layout.sections


def test_mixed_stable_order_and_filling_missing_fields():
    s = snapshot()
    read(s)
    result = patch(
        s,
        {"operation": "delete_entry", "target": "project_2"},
        {
            "operation": "update_project",
            "target": "project_3",
            "data": {"highlights": ["a"]},
        },
        {"operation": "add_project", "data": {"name": "D"}},
        {"operation": "add_project", "data": {"name": "E"}},
        {
            "operation": "reorder_entries",
            "target": "project",
            "order": ["project_3", "project_1"],
        },
        {"operation": "delete_section", "target": "custom_1"},
        {
            "operation": "add_section",
            "data": {"type": "CUSTOM", "title": "优势", "content": "**优秀**"},
        },
    )
    assert result["deleted"] == ["22"]
    a, b = result["sections"]
    assert [x["source"] for x in a["entries"]] == [3, 1, None, None]
    assert a["entries"][0]["fields"] == {"highlights": ["a"]}
    assert b["fields"]["content"] == "<p><strong>优秀</strong></p>"


def test_partial_and_empty():
    s = snapshot()
    read(s)
    c = {
        "operation": "update_project",
        "target": "project_1",
        "data": {"description": "x"},
    }
    result = patch(
        s,
        *([c] * 32),
        {**c, "data": {"description": "", "highlights": [], "role": None}},
    )
    assert result["sections"][0]["entries"][0]["fields"] == {
        "description": "",
        "highlights": [],
    }


@pytest.mark.parametrize(
    "data",
    [{"projectName": "x"}, {"presentation": {}}, {"highlights": 42}, {"name": []}],
)
def test_bad_structure(data):
    with pytest.raises(ValidationError):
        EditResumeArgs(changes=[{"operation": "add_project", "data": data}])


def test_reorder():
    s = snapshot()
    read(s)
    result = patch(
        s, {"operation": "reorder_sections", "order": ["custom_1", "project"]}
    )
    assert result["sections"][0]["id"] == "22"
    with pytest.raises(InvalidEdit):
        patch(s, {"operation": "reorder_sections", "order": ["custom_1", "custom_1"]})


def test_html():
    assert "<img" not in html("<img src=x>")
    assert "<ol>" in html("1. 设计\n2. 开发\n3. 验收")
    assert "[已隐藏]" in markdown("<p>联系 [已隐藏]</p>")
    assert "<br>" in html("A\nB")
    assert "List&lt;T&gt;" in html("List<T>")
    assert html("a" * 70000) == "<p>" + "a" * 70000 + "</p>"
    # 中文标点紧贴加粗往返不转义
    for raw in [
        "<p><strong>技术栈：</strong>FastAPI / LangChain</p>",
        "<ul>\n<li><strong>业务与权限：</strong>设计稿件工作台</li>\n</ul>",
        "<p>提升<strong>30%</strong>性能</p>",
        "<p>负责<strong>（核心）</strong>开发</p>",
    ]:
        md = markdown(raw)
        rendered = html(md)
        assert rendered == raw
        assert markdown(rendered) == md
    assert html("2 * 3 * 4") == "<p>2 * 3 * 4</p>"


def test_adapt():
    discover_tools()
    config = SimpleNamespace(
        provider="DEEPSEEK", model="deepseek-flash", url="https://api.deepseek.com/beta"
    )
    tools = adapt_tools(config, registry.schemas())
    assert all(t["function"]["strict"] for t in tools)
    params = next(
        t["function"]["parameters"]
        for t in tools
        if t["function"]["name"] == "edit_resume"
    )
    assert "anyOf" in params["properties"]["changes"]["items"]
    assert "title" in params["$defs"]["Custom"]["required"]
    config.url = "https://mock.invalid"
    assert all(
        "strict" not in t["function"] for t in adapt_tools(config, registry.schemas())
    )


def test_legacy_skills_render_human_readable_and_new_content_takes_precedence():
    legacy = {"category": "后端", "skills": [{"name": "Java", "level": "熟悉"}]}
    s = Snapshot.from_rows(
        [{"type": "SKILL", "contentId": "12", "data": {"items": [legacy]}}]
    )
    text = read(s).sections[0].items[0].content
    assert "技能分类" in text and "- Java（熟悉）" in text and "skills" not in text
    legacy["content"] = "<p>Python</p>"
    text = read(s).sections[0].items[0].content
    assert "Python" in text and "Java" not in text


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        (
            "BASIC",
            {
                "city": "杭州",
                "position": "Java 开发",
                "salary": "面议",
                "status": "在职",
            },
        ),
        (
            "WORK",
            {
                "company": "示例",
                "position": "开发",
                "description": "**职责**",
                "startDate": "2024-01",
            },
        ),
        (
            "EDU",
            {
                "school": "示例大学",
                "major": "数学",
                "studyType": "全日制",
                "degree": "本科",
            },
        ),
        (
            "PROJECT",
            {"name": "借阅系统", "role": "开发", "highlights": ["接口", "测试"]},
        ),
        ("SKILL", {"content": "**Java**"}),
        ("CUSTOM", {"title": "个人优势", "content": "**开发**"}),
        ("HONORS", {"content": "**奖学金**"}),
    ],
)
def test_all_sections_partial_updates(kind, fields):
    is_list = kind in {"WORK", "EDU", "PROJECT", "SKILL"}
    data = {"items": [{}]} if is_list else {}
    s = Snapshot.from_rows([{"contentId": "31", "type": kind, "data": data}])
    read(s)
    target = kind.lower() + ("_1" if is_list or kind == "CUSTOM" else "")
    change = {"operation": "update_" + kind.lower(), "target": target, "data": fields}
    section = patch(s, change)["sections"][0]
    values = (section["entries"][0] if is_list else section)["fields"]
    assert values == {
        k: html(v) if k in {"description", "content"} else v for k, v in fields.items()
    }
