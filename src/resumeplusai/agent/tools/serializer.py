"""仅从本次实际返回的字段提取说明，同类条目复用一份。"""

import json
from typing import Literal, get_origin

from pydantic import BaseModel


def serialize(result: BaseModel) -> tuple[dict, str]:
    data = result.model_dump(mode="json", exclude_none=True)
    descriptions = {}

    def visit(value, payload, group):
        for name, field in type(value).model_fields.items():
            if name not in payload:
                continue
            if field.description:
                group[name] = field.description
            child = getattr(value, name)
            if isinstance(child, BaseModel):
                visit(child, payload[name], group.setdefault(name + "{}", {}))
            elif isinstance(child, list):
                for item, raw in zip(child, payload[name], strict=True):
                    if not isinstance(item, BaseModel):
                        continue
                    # 同类条目合并说明，异构模块按 type 分组，区分同名字段。
                    tag = type(item).model_fields.get("type")
                    kind = (
                        raw["type"]
                        if tag
                        and get_origin(tag.annotation) is Literal
                        and "type" in raw
                        else ""
                    )
                    visit(item, raw, group.setdefault(f"{name}[{kind}]", {}))

    visit(result, data, descriptions)
    return data, json.dumps(
        {"schema": descriptions, "data": data},
        ensure_ascii=False,
        separators=(",", ":"),
    )
