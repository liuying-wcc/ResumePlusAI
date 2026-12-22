from ..core.contracts import ChatError
from ..mapper import resume_mapper as resumes
from ..mapper import resume_version_mapper as versions


async def publish(db, candidate, result, run, owner):
    rid = candidate["resume_id"]
    last = max(
        await resumes.counter(db, rid) or 0, await versions.maximum(db, rid) or 0
    )
    if not last:
        original = result.original_document
        if (
            not original
            or not original.get("content")
            or original == candidate["document_json"]
        ):
            raise ChatError("SAVE_FAILED", "未能确认修改前的原始简历，未生成版本")
        await versions.insert(
            db,
            resume_id=rid,
            user_id=run.user_id,
            version_no=1,
            request_id=f"original:{rid}",
            summary="原始简历",
            document_json=original,
            base_hash=candidate["base_hash"],
            is_adopted=False,
        )
        last = 1
    await resumes.advance(db, rid, owner, last + 1)
    return await versions.insert(
        db,
        **candidate,
        request_id=run.request_id,
        user_id=run.user_id,
        conversation_id=run.conversation_id,
        is_adopted=False,
        version_no=last + 1,
    )
