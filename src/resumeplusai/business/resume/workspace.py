"""一个回合一份简历工作副本。完整文档由 Java 持有。"""

import asyncio
import secrets
from contextlib import nullcontext
from dataclasses import dataclass, field

from ...prompts.templates import ContextPair, references_pair
from .client import CORRECTIONS, ResumeClient
from .editor import InvalidEdit, plan_edit
from .operations import EditResumeArgs
from .reader import read
from .references import Snapshot
from .responses import Quote
from .results import EditResumeResult, ReadResumeResult
from .schemas import LABELS, ReadResumeSectionArgs


@dataclass(repr=False)
class ResumeWorkspace:
    client: ResumeClient
    snapshot: Snapshot | None = field(default=None, init=False)
    suggestion_count: int = field(default=0, init=False)
    scope: str = field(default="", init=False)
    available: dict[str, str] = field(default_factory=dict, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def _material(self, quote: Quote, limit: asyncio.Semaphore | None = None):
        kind = quote.type
        label = "简历正文" if quote.source == "RESUME" else "AI 建议"
        item = {"来源": label + " · " + LABELS.get(kind, "模块排序")}
        if quote.operation:
            item["操作"] = quote.operation
        if quote.note:
            item["说明"] = quote.note
        if kind != "ORDER":
            # 独立投影建议，不能把建议里的条目序号当作正式模块的编辑目标。
            snapshot = Snapshot.from_rows([quote.model_dump(exclude_none=True)])
            item["内容"] = (
                read(snapshot)
                .sections[0]
                .model_dump(
                    exclude_none=True,
                    exclude={"ref": True, "items": {"__all__": {"ref"}}},
                )
            )
        if quote.contentId:
            # 显式引用和按需读取的建议都按 ID 定位，避免同名自定义模块混淆。
            current = await self._current(limit)
            for ref, row in current.sections.items():
                if row["contentId"] == quote.contentId:
                    item["对应正文模块"] = ref
                    break
        return item

    async def bind(
        self, conversation_id, references
    ) -> tuple[ContextPair | None, list[str]]:
        bound = await self.client.bind(conversation_id, references)
        self.scope = "_" + secrets.token_hex(5)
        if not bound.references and not bound.available:
            return None, []
        labels, referenced_items, available_lines = [], [], []
        for quote in bound.references:
            item = await self._material(quote)
            referenced_items.append(item)
            labels.append(item["来源"])
        for n, card in enumerate(bound.available, 1):
            alias = f"suggestion_{n}{self.scope}"
            self.available[alias] = card.id
            available_lines.append(f"未采纳建议 {alias} {card.type} {card.operation}")
        return references_pair(referenced_items, available_lines), labels

    async def _current(self, limit: asyncio.Semaphore | None) -> Snapshot:
        # 并行读取使用同一份经 Java 校验的初始数据，条目引用贯穿本轮。
        async with self._lock:
            if self.snapshot is None:
                async with limit or nullcontext():
                    response = await self.client.read()
                self.snapshot = Snapshot.from_rows(response.rows(), self.scope)
            return self.snapshot

    async def read(
        self, limit: asyncio.Semaphore, args: ReadResumeSectionArgs | None = None
    ) -> ReadResumeResult:
        if args and args.target in self.available:
            async with limit:
                quote = await self.client.suggestion(self.available[args.target])
            result = await self._material(quote, limit)
            return ReadResumeResult(sections=[], suggestion=result)
        return read(await self._current(limit), args)

    async def edit(
        self, limit: asyncio.Semaphore, args: EditResumeArgs
    ) -> EditResumeResult:
        # 编辑由工具执行器串行调度。Java 合并失败时不推进本轮工作副本。
        plan = plan_edit(await self._current(limit), args)
        async with limit:
            response = await self.client.submit(plan.patch)
        if response.rejected:
            raise InvalidEdit(response.rejected, CORRECTIONS[response.rejected])
        self.snapshot = plan.commit(None if response.unchanged else response.rows())
        self.suggestion_count = response.suggestionCount
        if response.unchanged:
            return EditResumeResult(suggestionCount=0, unchanged=True)
        return EditResumeResult(
            suggestionCount=self.suggestion_count,
            changeCount=len(args.changes),
            unchanged=False,
            summary=plan.summary,
        )
