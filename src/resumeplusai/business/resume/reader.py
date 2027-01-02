"""从本轮工作副本投影路线 B 10 模块可见字段，过滤内部标识并将富文本转换为 Markdown。"""

from .results import ReadResumeResult
from .rich_text import markdown
from .schemas import LISTS, MODELS


def _bullets_to_markdown(raw) -> list[str]:
    if not isinstance(raw, list):
        return []
    lines = []
    for elem in raw:
        if isinstance(elem, dict):
            content = elem.get("content")
            lines.append(markdown(content) if isinstance(content, str) and content else "")
        elif isinstance(elem, str):
            lines.append(markdown(elem) if elem else "")
    return lines


def visible_fields(kind: str, data: dict) -> dict:
    if kind == "BASIC":
        data = data.get("intent") or {}
    fields = {key: data[key] for key in MODELS[kind].model_fields if key in data}
    if isinstance(fields.get("content"), str):
        fields["content"] = markdown(fields["content"])
    if kind == "OPENSOURCE" and isinstance(fields.get("description"), str):
        fields["description"] = markdown(fields["description"])
    if kind in ("WORK", "INTERN") and "bullets" in fields:
        fields["bullets"] = _bullets_to_markdown(fields["bullets"])
    if kind == "PROJECT" and "highlights" in fields:
        fields["highlights"] = _bullets_to_markdown(fields["highlights"])
    return fields


def read(snapshot, args=None) -> ReadResumeResult:
    sections = []
    for ref, row in snapshot.sections.items():
        kind, data = row["type"], row["data"]
        target = args.target if args else None
        index = args.itemIndex if args else None
        if args and (
            (args.sectionType and args.sectionType != kind)
            or (
                args.sectionTitle
                and args.sectionTitle != (data.get("title") or "").strip()
            )
        ):
            continue
        if target and target != ref:
            if target not in snapshot.entries or snapshot.entries[target][0] != ref:
                continue
            current = snapshot.entries[target][1]
            if index and index != current:
                continue
            index = current
        section = {"ref": ref, "type": kind}
        if kind in LISTS:
            entries = [
                {"ref": key, "itemIndex": i, **visible_fields(kind, item)}
                for key, (parent, i, item) in snapshot.entries.items()
                if parent == ref and (not index or index == i)
            ]
            if index and not entries:
                continue
            section["items"] = entries
        elif index not in (None, 1):
            continue
        else:
            section.update(visible_fields(kind, data))
        sections.append(section)
    return ReadResumeResult(sections=sections)
