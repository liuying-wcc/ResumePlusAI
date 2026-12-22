from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from ..schema.dto import AttachQuery, ChatRequest, Owner
from ..schema.vo import StopVO
from ..service.chat_service import attach, stop, stream_chat

router = APIRouter(prefix="/chat")


@router.post("/stream")
async def chat(body: ChatRequest, request: Request):
    return StreamingResponse(
        stream_chat(body, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{request_id}/stop", response_model=StopVO)
async def cancel(request_id: UUID, body: Owner):
    status = await stop(body.userId, str(request_id))
    return {"requestId": str(request_id), "status": status}


@router.get("/{request_id}/stream")
async def resume(
    request_id: UUID,
    userId: int,
    resumeId: int,
    conversationId: int,
    offset: int = Query(0, ge=0),
    thinkingOffset: int = Query(0, ge=0),
):
    source = await attach(
        str(request_id),
        AttachQuery(
            userId=userId,
            resumeId=resumeId,
            conversationId=conversationId,
            offset=offset,
            thinkingOffset=thinkingOffset,
        ),
    )
    if source is None:
        raise HTTPException(404)
    return StreamingResponse(
        source,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
