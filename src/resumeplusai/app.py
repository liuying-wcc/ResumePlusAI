import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .agent.tools.registry import discover_tools
from .api.router import router
from .core.contracts import ChatError
from .core.db import engine
from .core.settings import settings
from .service import run_service as chat_run_service
from .service import streaming as cancellation
from .service.model_service import configured


def configure():
    logging.basicConfig(
        level=settings.log_level, format="%(levelname)s %(name)s %(message)s"
    )
    for name in ("openai", "httpx", "httpcore", "httpx2", "httpcore2", "sqlalchemy"):
        logging.getLogger(name).setLevel(logging.WARNING)


async def maintain(name, operation):
    while True:
        try:
            await operation()
        except Exception as exc:
            logging.warning(
                "maintenance failed job=%s type=%s", name, type(exc).__name__
            )
        await asyncio.sleep(30)


@asynccontextmanager
async def lifespan(app):
    configure()
    discover_tools()
    if not settings.internal_service_token:
        logging.warning(
            "未配置内部服务令牌，内部接口将拒绝请求。请为 Java 和 Python 设置相同的 AI_INTERNAL_SERVICE_TOKEN。"
        )
    if not configured(settings):
        logging.warning(
            "暂无可用模型，请检查 QWEN_API_KEY、DEEPSEEK_API_KEY、GLM_API_KEY 及对应的启用开关。"
        )
    workers = []
    if settings.db_name:
        workers.append(asyncio.create_task(maintain("expire", chat_run_service.expire)))
    try:
        yield
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await cancellation.shutdown()
        await engine.dispose()


def create_app():
    app = FastAPI(title="ResumePlusAI", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(ChatError)
    async def handle(request: Request, exc: ChatError):
        return JSONResponse(
            {"code": exc.code, "message": str(exc)},
            status_code=404 if exc.code == "NOT_FOUND" else 503,
        )

    return app
