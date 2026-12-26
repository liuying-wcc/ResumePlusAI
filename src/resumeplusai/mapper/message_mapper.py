"""一轮内单调 seq_no。首条助手消息维持稳定的展示 ID，各模型和工具正文只存一次。"""

from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import delete, func, select

from ..core.contracts import ACTIVE_RUNS, MessageRole, MessageStatus, now
from ..schema.model import AiMessage as M
from ..schema.model import AiRun as Run
from ..schema.model import AiToolCall


async def add(db, conversation, run, role, content, **fields):
    aggregate = role == MessageRole.ASSISTANT
    item = M(
        user_id=run.user_id,
        conversation_id=run.conversation_id,
        run_id=run.id,
        seq_no={MessageRole.SYSTEM: 1, MessageRole.USER: 2, MessageRole.ASSISTANT: 3}[
            role
        ],
        visible=role != MessageRole.SYSTEM,
        role=role,
        content=content,
        status=MessageStatus.PENDING if aggregate else MessageStatus.COMPLETED,
        started_at=now(),
        completed_at=None if aggregate else now(),
        **fields,
    )
    db.add(item)
    await db.flush()
    return item


async def record_references(db, mid, labels):
    user = await db.get(M, mid)
    user.protocol = {"references": labels}


async def assistant(db, run_id, message_id=None):
    stmt = select(M).filter_by(run_id=run_id, role=MessageRole.ASSISTANT, visible=True)
    if message_id is not None:
        stmt = stmt.where(M.id == message_id)
    return await db.scalar(stmt.with_for_update())


async def append(db, anchor, role, content, **fields):
    # 所有增量写入均已锁定 Run；独立任务同样按 Run 排序。
    seq = await db.scalar(select(func.max(M.seq_no)).where(M.run_id == anchor.run_id))
    item = M(
        user_id=anchor.user_id,
        conversation_id=anchor.conversation_id,
        run_id=anchor.run_id,
        seq_no=seq + 1,
        role=role,
        content=content,
        started_at=now(),
        status=MessageStatus.COMPLETED,
        **fields,
    )
    db.add(item)
    await db.flush()
    return item


async def model_segment(db, anchor, call):
    if call["call_no"] == 1:
        segment = anchor
    else:
        segment = await db.scalar(
            select(M).filter_by(run_id=anchor.run_id, call_id=call["call_id"])
        )
        if segment is None:
            segment = await append(
                db, anchor, MessageRole.ASSISTANT, "", call_id=call["call_id"]
            )
        segment.completed_at = call["finished_at"]
        segment.status = call["status"]
    segment.content = call["result"].content
    segment.thinking_content = call["result"].thinking_content
    if call["requests"] and not segment.protocol:
        segment.protocol = {"requests": True}
        # 先按请求顺序占位，工具未启动、取消、超时或乱序完成均不会破坏协议配对。
        for req in call["requests"]:
            receipt = await append(
                db,
                anchor,
                MessageRole.TOOL,
                '{"success":false,"error":{"code":"NOT_STARTED"}}',
                protocol={"tool_call_id": req["id"]},
            )
            receipt.status = "SKIPPED"
            db.add(
                AiToolCall(
                    run_id=anchor.run_id,
                    assistant_message_id=segment.id,
                    result_message_id=receipt.id,
                    model_call_id=call["call_id"],
                    provider_tool_call_id=req["id"],
                    tool_name=req["name"],
                    arguments=req["args"],
                    status="SKIPPED",
                    error_code="NOT_STARTED",
                )
            )
    if call.get("correction") and not segment.protocol:
        segment.protocol = {"corrected": True}
        await append(db, anchor, MessageRole.USER, call["correction"])
    return segment.id


async def input_ids(db, anchor, call):
    ids = anchor.input_message_ids
    if not call["refs"]:
        return ids
    # 排除未进入上下文的工具批次；通过模型调用 ID 区分不同批中的同名供应商 ID。
    entries = (
        await db.execute(
            select(M.id, M.role, M.call_id)
            .where(M.run_id == anchor.run_id, M.seq_no >= 3)
            .order_by(M.seq_no)
        )
    ).all()
    selected = []
    include = False
    for mid, role, call_id in entries:
        if role == "assistant":
            include = call_id in call["refs"]
        if include:
            selected.append(str(mid))
    return [*ids, *selected]


async def interrupt(db, anchor, status):
    note = (
        "本轮被取消，未完成的操作请先确认结果。"
        if status == MessageStatus.CANCELLED
        else "本轮执行失败，未完成的操作请先确认结果。"
    )
    await append(
        db, anchor, MessageRole.ASSISTANT, note, protocol={"interruption": True}
    )


PAGE_SIZE = 15


async def aggregate(db, anchors):
    by_run = {a.run_id: a for a in anchors if a.role == MessageRole.ASSISTANT}
    if not by_run:
        return
    text = defaultdict(list)
    thinking = defaultdict(list)
    stmt = (
        select(M)
        .where(M.run_id.in_(by_run), M.role == MessageRole.ASSISTANT)
        .order_by(M.seq_no)
    )
    for m in await db.scalars(stmt):
        if (m.protocol or {}).get("interruption"):
            continue
        text[m.run_id].append(m.content)
        thinking[m.run_id].append(m.thinking_content or "")
    for rid, anchor in by_run.items():
        anchor.display_text = "".join(text[rid])
        anchor.display_thinking = "".join(thinking[rid]) or None


async def page(db, cid, before):
    stmt = (
        select(M, Run.request_id)
        .join(Run, M.run_id == Run.id)
        .where(M.conversation_id == cid, M.visible.is_(True))
    )
    if before:
        stmt = stmt.where(M.id < before)
    rows = (await db.execute(stmt.order_by(M.id.desc()).limit(PAGE_SIZE + 1))).all()
    await aggregate(db, [m for m, _ in rows])
    return rows


@dataclass(frozen=True)
class HistoryRow:
    id: int
    role: str
    content: str
    requests: tuple
    tool_id: str | None
    references: tuple = ()


async def history(db, cid):
    if cid is None:
        return []
    stmt = (
        select(M.id, M.role, M.content, M.protocol)
        .join(Run, M.run_id == Run.id)
        .where(
            M.conversation_id == cid, Run.status.not_in(ACTIVE_RUNS), M.role != "system"
        )
        .order_by(M.run_id, M.seq_no)
    )
    rows = (await db.execute(stmt)).all()
    assistants = [r.id for r in rows if (r.protocol or {}).get("requests")]
    requests = defaultdict(list)
    if assistants:
        stmt = (
            select(AiToolCall)
            .where(AiToolCall.assistant_message_id.in_(assistants))
            .order_by(AiToolCall.result_message_id)
        )
        for tool in await db.scalars(stmt):
            requests[tool.assistant_message_id].append(
                (tool.provider_tool_call_id, tool.tool_name, tool.arguments)
            )
    return [
        HistoryRow(
            r.id,
            r.role,
            r.content,
            tuple(requests[r.id]),
            (r.protocol or {}).get("tool_call_id"),
            tuple((r.protocol or {}).get("references", ())),
        )
        for r in rows
        if r.content or r.id in requests
    ]


async def costs(db, cid):
    return (
        await db.execute(
            select(M.role, M.actual_cost, M.estimated_cost, M.currency).where(
                M.conversation_id == cid, M.visible.is_(True), M.role == "assistant"
            )
        )
    ).all()


async def remove(db, cid):
    await db.execute(delete(M).where(M.conversation_id == cid))


async def refresh(db, mid):
    item = await db.get(M, mid, populate_existing=True)
    if item:
        await aggregate(db, [item])
    return item
