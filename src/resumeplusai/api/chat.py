from uuid import UUID
from fastapi import APIRouter, Request, HTTPException, Query
from sqlalchemy import select
from ..database.session import Session
from ..models.ai_chat_run import AiChatRun
from ..repositories.conversation_repository import owned
from ..streaming.generation_registry import running
from ..streaming.events import event
from fastapi.responses import StreamingResponse

from ..schemas.chat import ChatRequest, Owner
from ..services.chat_service import stop, stream_chat

router = APIRouter(prefix="/chat")


@router.post("/stream")
async def chat(body: ChatRequest, request: Request):
    return StreamingResponse(stream_chat(body, request), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/{request_id}/stop")
async def cancel(request_id: UUID, body: Owner):
    status = await stop(body.userId, str(request_id))
    return {"requestId": str(request_id), "status": status}


@router.get("/{request_id}/stream")
async def resume(request_id: UUID, userId: int, resumeId: int, conversationId: int,
                 offset: int = Query(0, ge=0), thinkingOffset: int = Query(0, ge=0)):
    async with Session() as db:
        conversation = await db.scalar(owned(userId, resumeId).filter_by(id=conversationId))
        if not conversation:
            raise HTTPException(404)
        run = await db.scalar(select(AiChatRun).filter_by(
            request_id=str(request_id), conversation_id=conversationId, user_id=userId))
        if not run:
            raise HTTPException(404)
    feed = running.get((userId, str(request_id)))
    if feed is None or offset > feed.length or thinkingOffset > feed.thinking_length:
        # The final transaction may have committed between history and subscription.
        source = iter([event("error", code="REFRESH_HISTORY", message="请同步最新回答")])
    else:
        source = feed.subscribe(offset, thinkingOffset)
    return StreamingResponse(source, media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
