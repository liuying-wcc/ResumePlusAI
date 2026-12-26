from dataclasses import dataclass, field

from .schemas import LISTS


@dataclass
class Layout:
    """引用和增量均相对本轮原始快照，展示顺序由字典顺序决定。"""

    sections: dict = field(default_factory=dict)
    entries: dict = field(default_factory=dict)
    scope: str = ""
    counters: dict = field(default_factory=dict)
    deleted: list = field(default_factory=list)
    actions: list = field(default_factory=list)

    def allocate(self, prefix):
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}_{self.counters[prefix]}{self.scope}"


@dataclass
class Snapshot:
    sections: dict
    entries: dict
    layout: Layout
    original: list

    @classmethod
    def from_rows(cls, rows, scope=""):
        layout = Layout(scope=scope)
        for row in rows:
            kind = row["type"]
            key = layout.allocate("custom") if kind == "CUSTOM" else kind.lower()
            layout.sections[key] = {"id": row["contentId"], "type": kind, "fields": {}}
            if kind in LISTS:
                layout.entries[key] = {
                    layout.allocate(key): {"source": i, "fields": {}}
                    for i, _ in enumerate(row["data"].get("items") or [], 1)
                }
        return cls.bind(layout, rows, rows)

    @classmethod
    def bind(cls, layout, rows, original):
        sections = dict(zip(layout.sections, rows, strict=True))
        entries = {}
        for key, row in sections.items():
            section = layout.sections[key]
            if section["type"] != row["type"] or (
                section["id"] is not None and section["id"] != row["contentId"]
            ):
                raise ValueError("建议模块与修改结果不匹配")
            if key in layout.entries:
                pairs = zip(
                    layout.entries[key], row["data"].get("items") or [], strict=True
                )
                for i, (ref, item) in enumerate(pairs, 1):
                    entries[ref] = (key, i, item)
        return cls(sections, entries, layout, original)
