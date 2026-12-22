def main() -> None:
    import uvicorn

    from .core.settings import settings

    uvicorn.run(
        "resumeplusai.app:create_app",
        factory=True,
        host=settings.app_host,
        port=settings.app_port,
    )
