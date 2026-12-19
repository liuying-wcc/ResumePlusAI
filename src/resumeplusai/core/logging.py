import logging

from .config import settings


def configure():
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s %(message)s")
    for name in ("openai", "httpx", "httpcore", "sqlalchemy", "langchain"):
        logging.getLogger(name).setLevel(logging.WARNING)
