"""路线 B 全 10 模块快照读取、结构化补丁、公开链接保留与内置模块不可删除回归测试。"""

import pytest
from pydantic import ValidationError

from resumeplusai.business.resume.editor import InvalidEdit, build_patch, plan_edit
from resumeplusai.business.resume.operations import EditResumeArgs
from resumeplusai.business.resume.reader import read
from resumeplusai.business.resume.references import Snapshot
from resumeplusai.business.resume.responses import (
    Quote,
    ReadResumeResponse,
    SectionData,
)
from resumeplusai.business.resume.schemas import ReadResumeSectionArgs
from resumeplusai.business.resume.workspace import ResumeWorkspace


def _full_route_b_rows() -> list[dict]:
    return [
        {
            "contentId": "10",
            "type": "BASIC",
            "data": {
                "intent": {
                    "position": "后端研发工程师",
                    "city": "上海",
                    "salary": "30k-40k",
                    "status": "在职-考虑机会",
                }
            },
        },
        {
            "contentId": "11",
            "type": "SUMMARY",
            "data": {
                "items": [{"id": "sum-1", "content": "<p>5 年高并发后端架构经验</p>"}]
            },
        },
        {
            "contentId": "12",
            "type": "EDU",
            "data": {
                "items": [
                    {
                        "school": "复旦大学",
                        "major": "计算机科学与技术",
                        "degree": "本科",
                        "studyType": "全日制",
                        "startDate": "2017.09",
                        "endDate": "2021.06",
                        "expectedGraduation": False,
                        "gpa": "3.8/4.0",
                        "rank": "前 10%",
                        "courses": "操作系统、分布式系统",
                    }
                ]
            },
        },
        {
            "contentId": "13",
            "type": "WORK",
            "data": {
                "items": [
                    {
                        "company": "星辰科技",
                        "role": "高级后端工程师",
                        "department": "基础架构部",
                        "startDate": "2022.07",
                        "endDate": "",
                        "isCurrent": True,
                        "techStack": ["Java", "Spring Boot", "Redis"],
                        "bullets": [
                            {"id": "b-101", "content": "<p>主导订单中心重构，P99 降低 <strong>40%</strong></p>"},
                            {"id": "b-102", "content": "<p>设计分库分表方案支撑日均千万写入</p>"},
                        ],
                    }
                ]
            },
        },
        {
            "contentId": "14",
            "type": "INTERN",
            "data": {
                "items": [
                    {
                        "company": "云帆互娱",
                        "role": "后端开发实习生",
                        "department": "支付组",
                        "startDate": "2020.07",
                        "endDate": "2020.11",
                        "isCurrent": False,
                        "techStack": ["Go", "MySQL"],
                        "bullets": [
                            {"id": "ib-1", "content": "<p>实现异步对账任务</p>"}
                        ],
                    }
                ]
            },
        },
        {
            "contentId": "15",
            "type": "PROJECT",
            "data": {
                "items": [
                    {
                        "name": "分布式任务调度平台",
                        "role": "核心开发",
                        "startDate": "2023.01",
                        "endDate": "2023.10",
                        "isCurrent": False,
                        "link": "https://github.com/example/scheduler",
                        "techStack": ["Java", "Netty"],
                        "description": "面向企业内部的高可用调度引擎",
                        "highlights": [
                            {"id": "ph-1", "content": "<p>基于时间轮算法支持 <strong>10 万级</strong>定时任务</p>"}
                        ],
                    }
                ]
            },
        },
        {
            "contentId": "16",
            "type": "OPENSOURCE",
            "data": {
                "items": [
                    {
                        "projectName": "apache/dubbo",
                        "date": "2024.03",
                        "projectUrl": "https://github.com/apache/dubbo",
                        "contributionUrl": "https://github.com/apache/dubbo/pull/12345",
                        "description": "<p>修复 <strong>Triple</strong> 协议流控边界问题</p>",
                    }
                ]
            },
        },
        {
            "contentId": "17",
            "type": "SKILL",
            "data": {
                "items": [
                    {"id": "sk-1", "name": "后端核心", "content": "<p>精通 Java、JVM 调优与 MySQL 索引优化</p>"}
                ]
            },
        },
        {
            "contentId": "18",
            "type": "HONORS",
            "data": {
                "items": [
                    {"id": "hn-1", "content": "<p>ACM-ICPC 区域赛银牌</p>"}
                ]
            },
        },
        {
            "contentId": "19",
            "type": "CUSTOM",
            "data": {
                "title": "技术博客",
                "content": "<p>累计输出 30 篇分布式源码解析</p>",
            },
        },
    ]


def test_read_all_10_route_b_modules():
    # 先经 ReadResumeResponse 强校验模拟 Java 返回体
    parsed = ReadResumeResponse.model_validate({"sections": _full_route_b_rows()})
    snap = Snapshot.from_rows(parsed.rows(), scope="_abc12")
    result = read(snap)

    kinds = [s.type for s in result.sections]
    assert kinds == [
        "BASIC",
        "SUMMARY",
        "EDU",
        "WORK",
        "INTERN",
        "PROJECT",
        "OPENSOURCE",
        "SKILL",
        "HONORS",
        "CUSTOM",
    ]

    by_type = {s.type: s for s in result.sections}
    assert by_type["BASIC"].position == "后端研发工程师"
    assert "**40%**" in by_type["WORK"].items[0].bullets[0]
    assert by_type["PROJECT"].items[0].link == "https://github.com/example/scheduler"
    assert by_type["PROJECT"].items[0].description == "面向企业内部的高可用调度引擎"
    assert "**10 万级**" in by_type["PROJECT"].items[0].highlights[0]
    assert by_type["OPENSOURCE"].items[0].projectUrl == "https://github.com/apache/dubbo"
    assert by_type["OPENSOURCE"].items[0].contributionUrl == "https://github.com/apache/dubbo/pull/12345"
    assert "**Triple**" in by_type["OPENSOURCE"].items[0].description
    assert by_type["HONORS"].items[0].content == "ACM-ICPC 区域赛银牌"
    assert by_type["CUSTOM"].title == "技术博客"

    # 按标题读取 CUSTOM 模块
    custom_only = read(snap, ReadResumeSectionArgs(sectionTitle="技术博客"))
    assert len(custom_only.sections) == 1
    assert custom_only.sections[0].type == "CUSTOM"


def test_edit_work_bullets_preserves_ids_and_converts_html():
    snap = Snapshot.from_rows(_full_route_b_rows())
    work_item_ref = next(ref for ref, (parent, _, _) in snap.entries.items() if parent == "work")

    args = EditResumeArgs.model_validate(
        {
            "changes": [
                {
                    "operation": "update_work",
                    "target": work_item_ref,
                    "data": {
                        "bullets": [
                            "主导订单中心重构，P99 降低 **55%**",
                            "设计分库分表方案支撑日均千万写入",
                            "沉淀全链路压测平台覆盖核心链路",
                        ]
                    },
                }
            ]
        }
    )
    patch, summary = build_patch(snap, args)
    assert "修改工作经历" in summary
    work_section = next(s for s in patch["sections"] if s["type"] == "WORK")
    bullets_patch = work_section["entries"][0]["fields"]["bullets"]
    assert len(bullets_patch) == 3
    # 前两条保留原 bullet ID，第三条新增无 ID
    assert bullets_patch[0]["id"] == "b-101"
    assert "<strong>55%</strong>" in bullets_patch[0]["content"]
    assert bullets_patch[1]["id"] == "b-102"
    assert "id" not in bullets_patch[2]


def test_edit_project_and_opensource_urls_and_rich_vs_plain():
    snap = Snapshot.from_rows(_full_route_b_rows())
    proj_ref = next(ref for ref, (parent, _, _) in snap.entries.items() if parent == "project")
    os_ref = next(ref for ref, (parent, _, _) in snap.entries.items() if parent == "opensource")

    args = EditResumeArgs.model_validate(
        {
            "changes": [
                {
                    "operation": "update_project",
                    "target": proj_ref,
                    "data": {
                        "link": "https://github.com/example/scheduler-v2",
                        "description": "面向多集群的高可用分布式任务调度引擎",
                    },
                },
                {
                    "operation": "update_opensource",
                    "target": os_ref,
                    "data": {
                        "contributionUrl": "https://github.com/apache/dubbo/pull/99999",
                        "description": "优化 **Triple** 协议流控并补齐单测",
                    },
                },
            ]
        }
    )
    patch, _ = build_patch(snap, args)
    proj_fields = next(s for s in patch["sections"] if s["type"] == "PROJECT")["entries"][0]["fields"]
    os_fields = next(s for s in patch["sections"] if s["type"] == "OPENSOURCE")["entries"][0]["fields"]

    assert proj_fields["link"] == "https://github.com/example/scheduler-v2"
    # PROJECT.description 是纯文本，不包裹 <p>
    assert proj_fields["description"] == "面向多集群的高可用分布式任务调度引擎"
    assert os_fields["contributionUrl"] == "https://github.com/apache/dubbo/pull/99999"
    # OPENSOURCE.description 是富文本，转为 HTML
    assert "<strong>Triple</strong>" in os_fields["description"]


@pytest.mark.parametrize("target", ["basic", "summary", "edu", "work", "intern", "project", "opensource", "skill", "honors"])
def test_delete_builtin_section_rejected(target):
    snap = Snapshot.from_rows(_full_route_b_rows())
    args = EditResumeArgs.model_validate(
        {"changes": [{"operation": "delete_section", "target": target}]}
    )
    with pytest.raises(InvalidEdit) as exc_info:
        plan_edit(snap, args)
    assert exc_info.value.code == "BUILTIN_SECTION_IMMUTABLE"


def test_add_builtin_section_rejected_by_schema():
    with pytest.raises(ValidationError):
        EditResumeArgs.model_validate(
            {
                "changes": [
                    {
                        "operation": "add_section",
                        "data": {"type": "WORK", "title": "重复工作经历"},
                    }
                ]
            }
        )


def test_custom_section_add_delete_and_reorder_pins_basic_first():
    snap = Snapshot.from_rows(_full_route_b_rows())
    existing_custom_ref = next(ref for ref, row in snap.sections.items() if row["type"] == "CUSTOM")

    args = EditResumeArgs.model_validate(
        {
            "changes": [
                {
                    "operation": "add_section",
                    "data": {
                        "type": "CUSTOM",
                        "title": "专利与论文",
                        "content": "发表分布式一致性专利 **1 篇**",
                    },
                },
                {"operation": "delete_section", "target": existing_custom_ref},
                {"operation": "reorder_sections", "order": ["project", "work", "basic"]},
            ]
        }
    )
    patch, summary = build_patch(snap, args)
    assert patch["deleted"] == ["19"]
    assert patch["sections"][0]["type"] == "BASIC"
    customs = [s for s in patch["sections"] if s["type"] == "CUSTOM"]
    assert len(customs) == 1
    assert customs[0]["id"] is None
    assert customs[0]["fields"]["title"] == "专利与论文"
    assert "<strong>1 篇</strong>" in customs[0]["fields"]["content"]
    assert "调整模块顺序" in summary


@pytest.mark.asyncio
async def test_workspace_material_handles_list_and_order_quotes():
    ws = ResumeWorkspace(client=None)  # type: ignore[arg-type]
    ws.snapshot = Snapshot.from_rows(_full_route_b_rows())

    honors_quote = Quote(
        source="SUGGESTION",
        type="HONORS",
        contentId="18",
        operation="UPDATE",
        note="精简表述",
        data=SectionData(items=[{"id": "hn-1", "content": "<p>ACM 区域赛银牌</p>"}]),
    )
    item = await ws._material(honors_quote)
    assert item["来源"] == "AI 建议 · 荣誉与证书"
    assert item["对应正文模块"] == "honors"
    assert item["内容"]["items"][0]["content"] == "ACM 区域赛银牌"

    order_quote = Quote(
        source="SUGGESTION",
        type="ORDER",
        contentId="0",
        operation="REORDER",
        data=SectionData(),
    )
    order_item = await ws._material(order_quote)
    assert order_item["来源"] == "AI 建议 · 模块排序"
    assert "内容" not in order_item
