from secrets import compare_digest

from fastapi import Header, HTTPException

from .config import settings


def internal(x_ai_service_token: str = Header(default="")):
    secret = settings.internal_service_token.get_secret_value()
    if not secret or not compare_digest(secret.encode(), x_ai_service_token.encode()):
        raise HTTPException(403, "内部访问受限")
