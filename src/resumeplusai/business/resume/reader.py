"""从本轮工作副本投影可见字段，过滤内部标识并将富文本转换为 Markdown。"""

from .responses import LegacySkillGroup
from .results import ReadResumeResult
from .rich_text import markdown
from .schemas import LISTS, MODELS


def legacy_skill(data):
    group = LegacySkillGroup.model_validate(data)
    lines = []
    if group.category:
        lines.append(f"技能分类：{group.category}")
    for skill in group.skills or []:
        if skill.name:
            suffix = f"（{skill.level}）" if skill.level not in (None, "") else ""
            lines.append(f"- {skill.name}{suffix}")
    return "\n".join(lines) or None


def visible_fields(kind, data):
    if kind == "BASIC":
        data = data.get("intent") or {}
    fields = {key: data[key] for key in MODELS[kind].model_fields if key in data}
    for key in ("content", "description"):
        if isinstance(fields.get(key), str):
            fields[key] = markdown(fields[key])
    if kind in LISTS and "text" in data:
        fields["text"] = data["text"]
    if kind == "WORK" and data.get("current") not in (None, ""):
        current = data["current"]
        fields["current"] = {"true": True, "false": False}.get(current, current)
    if kind == "SKILL":
        if not isinstance(data.get("content"), str):
            fields["content"] = legacy_skill(data)
        if "level" in data:
            fields["level"] = data["level"]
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
