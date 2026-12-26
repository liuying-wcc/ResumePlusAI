import logging

from .settings import settings


def configure_logging():
    logging.basicConfig(
        level=settings.log_level, format="%(levelname)s %(name)s %(message)s"
    )
    for name in ("openai", "httpx", "httpcore", "httpx2", "httpcore2", "sqlalchemy"):
        logging.getLogger(name).setLevel(logging.WARNING)
