"""每次提交相对原始快照的累计修改。仅在 Java 校验成功后发布新的工作副本。"""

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


def assign(dest, values, original):
    check(values, "请提供要填写的字段。")
    for key, value in values.items():
        old = original.get(key)
        rich = key in ("description", "content")
        if value == (markdown(old) if rich and old else old):
            dest.pop(key, None)
        else:
            dest[key] = html(value) if rich else value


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

    def add(kind, index=None):
        key = layout.allocate("custom") if kind == "CUSTOM" else kind.lower()
        check(key not in sections, "该模块已经存在。")
        insert(sections, key, {"id": None, "type": kind, "fields": {}}, index)
        if kind in LISTS:
            items[key] = {}
        return key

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
            key = add(kind, c.index)
            values = c.data.model_dump(exclude_none=True, exclude={"type"})
            check(
                kind == "CUSTOM"
                or (kind == "HONORS" and "title" not in values)
                or not values
            )
            if kind == "CUSTOM":
                check(values.get("title", "").strip(), "新增自定义模块需要标题。")
            if values:
                assign(sections[key]["fields"], values, {})
        elif op.startswith("add_"):
            kind = op[4:].upper()
            key = kind.lower()
            if key not in sections:
                add(kind)
            entry = {"source": None, "fields": {}}
            assign(entry["fields"], c.data.model_dump(exclude_none=True), {})
            ref = layout.allocate(key)
            parents[ref] = key
            insert(items[key], ref, entry, c.index)
        else:
            target = c.target
            key = parents.get(target, target)
            entry = target in parents
            check(key in sections, "目标不存在，请核对模块或条目标识。")
            section = sections[key]
            kind = section["type"]
            if op == "delete_section":
                check(not entry)
                if section["id"] is not None:
                    layout.deleted.append(section["id"])
                del sections[key]
                for ref in items.pop(key, {}):
                    del parents[ref]
            elif op == "reorder_entries":
                check(not entry and kind in LISTS)
                items[key] = reorder(items[key], c.order)
            elif op == "delete_entry":
                check(entry)
                del items[key][target]
                del parents[target]
            else:
                check(
                    kind == op[7:].upper() and entry == (kind in LISTS),
                    "操作类型需与目标匹配，更新经历请使用条目标识。",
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
                assign(dest, c.data.model_dump(exclude_none=True), old)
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
