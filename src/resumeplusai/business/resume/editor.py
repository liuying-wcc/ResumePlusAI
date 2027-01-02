"""每次提交相对原始快照的累计修改（路线 B 10 模块）。仅在 Java 校验成功后发布新工作副本。"""

from copy import deepcopy
from dataclasses import dataclass

from .references import Layout, Snapshot
from .rich_text import html, markdown
from .schemas import LABELS, LISTS


class InvalidEdit(ValueError):
    def __init__(self, code, suggestion):
        self.code = code
        super().__init__(suggestion)


def check(valid, suggestion="检查目标类型及操作顺序。"):
    if not valid:
        raise InvalidEdit("INVALID_TARGET", suggestion)


def reorder(rows, order):
    selected = set(order)
    check(
        len(order) == len(selected) and selected <= rows.keys(),
        "请使用待排序对象的有效标识，不要重复。",
    )
    replacements = iter(order)
    keys = [next(replacements) if key in selected else key for key in rows]
    return {key: rows[key] for key in keys}


def insert(rows, key, value, index=None):
    rows[key] = value
    if index is not None:
        for old in list(rows)[index - 1 : -1]:
            rows[old] = rows.pop(old)


def _is_rich_field(kind: str, key: str) -> bool:
    if key == "content":
        return True
    return kind == "OPENSOURCE" and key == "description"


def _normalize_old_bullets(raw) -> list[tuple[str | None, str]]:
    if not isinstance(raw, list):
        return []
    result = []
    for elem in raw:
        if isinstance(elem, dict):
            bid = elem.get("id") if isinstance(elem.get("id"), str) else None
            text = elem.get("content") if isinstance(elem.get("content"), str) else ""
            result.append((bid, markdown(text) if text else ""))
        elif isinstance(elem, str):
            result.append((None, markdown(elem) if elem else ""))
    return result


def _build_bullets_patch(new_lines: list[str], old_raw) -> list[dict]:
    old_pairs = _normalize_old_bullets(old_raw)
    patched = []
    for i, line in enumerate(new_lines):
        entry = {"content": html(line) if line else ""}
        if i < len(old_pairs) and old_pairs[i][0]:
            entry["id"] = old_pairs[i][0]
        patched.append(entry)
    return patched


def assign(kind: str, dest: dict, values: dict, original: dict):
    check(bool(values), "请提供要填写的字段。")
    for key, value in values.items():
        old = original.get(key)
        if key in ("bullets", "highlights"):
            old_md = [text for _, text in _normalize_old_bullets(old)]
            if value == old_md:
                dest.pop(key, None)
            else:
                dest[key] = _build_bullets_patch(value, old)
        elif _is_rich_field(kind, key):
            old_md = markdown(old) if isinstance(old, str) and old else old
            if value == old_md:
                dest.pop(key, None)
            else:
                dest[key] = html(value) if value else ""
        else:
            if value == old:
                dest.pop(key, None)
            else:
                dest[key] = value


@dataclass
class EditPlan:
    layout: Layout
    original: list

    @property
    def patch(self):
        sections = []
        for key, row in self.layout.sections.items():
            section = dict(row)
            if key in self.layout.entries:
                section["entries"] = list(self.layout.entries[key].values())
            sections.append(section)
        return {"sections": sections, "deleted": self.layout.deleted}

    @property
    def summary(self):
        return "、".join(dict.fromkeys(self.layout.actions))[:120]

    def commit(self, rows):
        if rows is None:
            self.layout.actions.clear()
            rows = self.original
        return Snapshot.bind(self.layout, rows, self.original)


def plan_edit(snapshot, args):
    layout = deepcopy(snapshot.layout)
    sections, items = layout.sections, layout.entries
    originals = {row["contentId"]: row["data"] for row in snapshot.original}
    parents = {ref: key for key, group in items.items() for ref in group}

    for c in args.changes:
        op = c.operation
        if op == "reorder_sections":
            ordered = reorder(sections, c.order)
            sections.clear()
            sections.update(ordered)
            layout.actions.append("调整模块顺序")
            continue

        if op == "add_section":
            kind = c.data.type
            if kind != "CUSTOM":
                raise InvalidEdit(
                    "BUILTIN_SECTION_IMMUTABLE",
                    "九大内置标准模块已存在且不可重复新增，仅允许新增自定义模块 CUSTOM。",
                )
            key = layout.allocate("custom")
            insert(sections, key, {"id": None, "type": "CUSTOM", "fields": {}}, c.index)
            values = c.data.model_dump(exclude_none=True, exclude={"type"})
            check(values.get("title", "").strip(), "新增自定义模块需要非空标题。")
            assign("CUSTOM", sections[key]["fields"], values, {})
            layout.actions.append("新增" + LABELS["CUSTOM"])
            continue

        if op.startswith("add_"):
            kind = op[4:].upper()
            key = kind.lower()
            check(key in sections, f"未找到 {LABELS.get(kind, kind)} 模块，请先读取完整简历。")
            entry = {"source": None, "fields": {}}
            assign(kind, entry["fields"], c.data.model_dump(exclude_none=True), {})
            ref = layout.allocate(key)
            parents[ref] = key
            insert(items[key], ref, entry, c.index)
            layout.actions.append("新增" + LABELS[kind])
            continue

        target = c.target
        key = parents.get(target, target)
        entry = target in parents
        check(key in sections, "目标不存在，请核对模块或条目标识。")
        section = sections[key]
        kind = section["type"]

        if op == "delete_section":
            check(not entry, "delete_section 仅作用于整模块，删条目请使用 delete_entry。")
            if kind != "CUSTOM":
                raise InvalidEdit(
                    "BUILTIN_SECTION_IMMUTABLE",
                    "九大内置标准模块不可删除；若不希望展示该模块，请删除其全部条目留空即可。",
                )
            if section["id"] is not None:
                layout.deleted.append(section["id"])
            del sections[key]
            for ref in items.pop(key, {}):
                del parents[ref]
        elif op == "reorder_entries":
            check(not entry and kind in LISTS, "reorder_entries 仅适用于列表模块的模块标识。")
            items[key] = reorder(items[key], c.order)
        elif op == "delete_entry":
            check(entry, "delete_entry 必须指定列表条目标识。")
            del items[key][target]
            del parents[target]
        else:
            check(
                kind == op[7:].upper() and entry == (kind in LISTS),
                "操作类型需与目标匹配，更新列表经历请使用条目标识。",
            )
            old = originals.get(section["id"], {})
            if entry:
                item = items[key][target]
                dest = item["fields"]
                source = item["source"]
                old = old["items"][source - 1] if source else {}
            else:
                dest = section["fields"]
                if kind == "BASIC":
                    old = old.get("intent") or {}
            assign(kind, dest, c.data.model_dump(exclude_none=True), old)

        verb = {"delete": "删除", "add": "新增", "update": "修改", "reorder": "排序"}[
            op.split("_")[0]
        ]
        layout.actions.append(verb + LABELS[kind])

    if "basic" in sections:
        layout.sections = {"basic": sections["basic"], **sections}
    return EditPlan(layout, snapshot.original)


def build_patch(snapshot, args):
    plan = plan_edit(snapshot, args)
    return plan.patch, plan.summary
