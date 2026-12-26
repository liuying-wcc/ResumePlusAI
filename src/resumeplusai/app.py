import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.exception_handlers import register_exception_handlers
from .api.router import router
from .business.registry import discover_tools
from .core.db import engine
from .core.logging_config import configure_logging
from .core.settings import settings
from .infrastructure.java_client import java
from .service import run_service, streaming
from .service.model_service import configured
from .tasks.maintenance import start_maintenance_tasks, stop_maintenance_tasks

log = logging.getLogger(__name__)


def check_configuration():
    if not settings.internal_service_token:
        log.warning(
            "未配置内部服务令牌，内部接口将拒绝请求。请为 Java 和 Python 设置相同的 AI_INTERNAL_SERVICE_TOKEN。"
        )
    if not configured(settings):
        log.warning(
            "暂无可用模型，请检查 QWEN_API_KEY、DEEPSEEK_API_KEY、GLM_API_KEY 及对应的启用开关。"
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    discover_tools()
    check_configuration()
    async with java.lifespan():
        if settings.db_name:
            await run_service.interrupt_orphans()
        maintenance_tasks = start_maintenance_tasks()
        try:
            yield
        finally:
            await stop_maintenance_tasks(maintenance_tasks)
            await streaming.shutdown()
            await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title="ResumePlusAI", lifespan=lifespan)
    app.include_router(router)
    register_exception_handlers(app)
    return app
