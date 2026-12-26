import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError

from resumeplusai.api import conversation_router
from resumeplusai.app import create_app
from resumeplusai.core.contracts import ChatError, RequestError
from resumeplusai.core.settings import settings


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "db_name", "")
    monkeypatch.setattr(settings, "internal_service_token", SecretStr("test"))
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        client.headers["X-AI-Service-Token"] = "test"
        yield client


@pytest.mark.parametrize(
    "error,status,code",
    [
        (RequestError(404), 404, "NOT_FOUND"),
        (RequestError(422, "模型未启用"), 422, "UNPROCESSABLE_ENTITY"),
        (ChatError("BUSY", "已有回答正在生成"), 409, "BUSY"),
        (ChatError("MODEL_TIMEOUT", "模型响应超时"), 504, "MODEL_TIMEOUT"),
        (SQLAlchemyError("private"), 503, "DATABASE_ERROR"),
        (RuntimeError("private"), 500, "INTERNAL_ERROR"),
    ],
)
def test_global_errors(client, monkeypatch, error, status, code):
    async def fail(query):
        raise error

    monkeypatch.setattr(conversation_router, "handle", fail)
    response = client.post(
        "/internal/ai/conversations", json={"action": "list", "userId": 1, "resumeId": 2}
    )
    assert response.status_code == status
    assert response.json()["code"] == code
    assert response.json()["message"]
    assert "private" not in response.text


def test_http_errors(client):
    response = client.post("/internal/ai/conversations", json={"action": "private"})
    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_ARGUMENT"
    assert "private" not in response.text

    response = client.post("/health")
    assert response.status_code == 405
    assert "GET" in response.headers["allow"]
    assert response.json()["code"] == "METHOD_NOT_ALLOWED"

    response = client.get("/internal/ai/models", headers={"X-AI-Service-Token": "bad"})
    assert response.status_code == 403
    assert response.json()["code"] == "FORBIDDEN"
