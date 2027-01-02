from uuid import UUID

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from ..business.recommend.service import stop_recommend, stream_recommend_step
from ..schema.dto import Owner, RecommendStepRequest
from ..schema.vo import StopVO

router = APIRouter(prefix="/recommend")


@router.post("/step")
async def recommend_step(body: RecommendStepRequest):
    return StreamingResponse(
        stream_recommend_step(body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{request_id}/stop", response_model=StopVO)
async def cancel_recommend(request_id: UUID, body: Owner):
    status = await stop_recommend(body.userId, str(request_id))
    return {"requestId": str(request_id), "status": status}
