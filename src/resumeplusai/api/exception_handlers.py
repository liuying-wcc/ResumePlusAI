import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.utils import is_body_allowed_for_status_code
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from ..core.contracts import ChatError, RequestError

log = logging.getLogger(__name__)

CHAT_STATUS = {
    "NOT_FOUND": 404,
    "BUSY": 409,
    "ID_CONFLICT": 409,
    "CALL_CONFLICT": 409,
    "CANCELLED": 409,
    "EXPIRED": 410,
    "CONTEXT_LIMIT": 422,
    "MODEL_RATE_LIMIT": 429,
    "MODEL_AUTH_FAILED": 502,
    "MODEL_TIMEOUT": 504,
    "CHAT_TIMEOUT": 504,
}


def error_response(status, code, message, headers=None):
    return JSONResponse(
        {"code": code, "message": message}, status_code=status, headers=headers
    )


async def handle_chat_error(request: Request, exc: ChatError):
    return error_response(CHAT_STATUS.get(exc.code, 503), exc.code, str(exc))


async def handle_request_error(request: Request, exc: RequestError):
    status = HTTPStatus(exc.status)
    return error_response(status, status.name, exc.detail or status.phrase)


async def handle_validation_error(request: Request, exc: RequestValidationError):
    # 校验错误可能包含原始简历、对话或请求头。
    return error_response(422, "INVALID_ARGUMENT", "请求参数无效")


async def handle_http_error(request: Request, exc: HTTPException):
    if not is_body_allowed_for_status_code(exc.status_code):
        return Response(status_code=exc.status_code, headers=exc.headers)
    try:
        code = HTTPStatus(exc.status_code).name
    except ValueError:
        code = f"HTTP_{exc.status_code}"
    return error_response(exc.status_code, code, exc.detail, exc.headers)


async def handle_database_error(request: Request, exc: SQLAlchemyError):
    log.error("database failed type=%s", type(exc).__name__)
    return error_response(503, "DATABASE_ERROR", "数据库服务暂不可用")


async def handle_unexpected_error(request: Request, exc: Exception):
    log.error("request failed type=%s", type(exc).__name__)
    return error_response(500, "INTERNAL_ERROR", "服务内部错误")


def register_exception_handlers(app: FastAPI):
    app.add_exception_handler(ChatError, handle_chat_error)
    app.add_exception_handler(RequestError, handle_request_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(HTTPException, handle_http_error)
    app.add_exception_handler(SQLAlchemyError, handle_database_error)
    app.add_exception_handler(Exception, handle_unexpected_error)
