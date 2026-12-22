from functools import reduce
from operator import or_
from typing import Annotated, Literal

from pydantic import Field, create_model

from .schemas import LABELS, LISTS, MODELS, Input, Kind


class Insert(Input):
    index: int | None = Field(
        None, ge=1, description="插入后的展示序号，从 1 开始，省略或 null 时追加到末尾"
    )


class Delete(Input):
    operation: Literal["delete_entry", "delete_section"] = Field(
        description="删除条目或整个模块。删除 basic 仅隐藏抬头，保留身份和模板设置。"
    )
    target: str = Field(
        description="delete_entry 指定条目标识，delete_section 指定模块标识"
    )


class ReorderEntries(Input):
    operation: Literal["reorder_entries"] = Field(description="调整模块内的条目顺序")
    target: str = Field(description="待排序的列表模块标识，如 project")
    order: list[str] = Field(description="按新顺序列出条目标识，未列出的条目保持原位")


class ReorderSections(Input):
    operation: Literal["reorder_sections"] = Field(description="调整简历模块顺序")
    order: list[str] = Field(
        description="按新顺序列出模块标识，未列出的模块保持原位，basic 固定首位"
    )


class NewSection(Input):
    type: Kind = Field(description="新增模块类型，BASIC 恢复已隐藏的抬头")
    title: str | None = Field(
        None, description="自定义模块标题，仅 CUSTOM 可填且不能为空"
    )
    content: str | None = Field(
        None, description="CUSTOM 或 HONORS 模块正文，支持 Markdown"
    )


class AddSection(Insert):
    operation: Literal["add_section"] = Field(description="新增一个简历模块")
    data: NewSection = Field(description="新模块的类型及初始内容")


def operations():
    result = [Delete, ReorderEntries, ReorderSections, AddSection]
    for kind, model in MODELS.items():
        name = kind.lower()
        label = LABELS[kind]
        entry = kind in LISTS
        example = f"{name}_1" if entry or kind == "CUSTOM" else name
        data_description = f"{label}中需要更新的字段"
        if kind == "PROJECT":
            data_description += "，highlights 整组替换，追加时保留原项"
        result.append(
            create_model(
                "Update" + name.title(),
                __base__=Input,
                operation=(
                    Literal[f"update_{name}"],
                    Field(description=f"修改{label}"),
                ),
                target=(
                    str,
                    Field(
                        description=f"{label}{'条目' if entry else '模块'}标识，如 {example}"
                    ),
                ),
                data=(model, Field(description=data_description)),
            )
        )
        if entry:
            result.append(
                create_model(
                    "Add" + name.title(),
                    __base__=Insert,
                    operation=(
                        Literal[f"add_{name}"],
                        Field(description=f"新增{label}条目，缺少模块时自动创建"),
                    ),
                    data=(model, Field(description=f"新{label}条目的内容")),
                )
            )
    return reduce(or_, result)


Change = Annotated[operations(), Field(discriminator="operation")]


class EditResumeArgs(Input):
    changes: list[Change] = Field(
        min_length=1,
        description="按顺序执行的简历操作，至少一项。更新时缺省或 null 保留原值，允许清空的字段传空字符串或空数组。",
    )
