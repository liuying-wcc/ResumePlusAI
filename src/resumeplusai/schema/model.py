from sqlalchemy import (
    CHAR,
    DECIMAL,
    JSON,
    BigInteger,
    Boolean,
    Computed,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.dialects.mysql import DATETIME, LONGTEXT, TINYINT
from sqlalchemy.orm import DeclarativeBase, mapped_column

from ..core.contracts import now


class Base(DeclarativeBase):
    id = mapped_column(BigInteger, primary_key=True)
    created_at = mapped_column(DATETIME(fsp=3), default=now)
    updated_at = mapped_column(DATETIME(fsp=3), default=now, onupdate=now)


class AiRun(Base):
    __tablename__ = "ai_run"
    user_id = mapped_column(BigInteger, nullable=False)
    conversation_id = mapped_column(BigInteger, index=True)
    request_id = mapped_column(String(36), nullable=False)
    client_message_id = mapped_column(String(80), nullable=False)
    request_hash = mapped_column(CHAR(64), nullable=False)
    model_code = mapped_column(String(20), nullable=False)
    user_message_id = mapped_column(BigInteger, nullable=True)
    final_message_id = mapped_column(BigInteger, nullable=True)
    run_config = mapped_column(JSON(none_as_null=True))
    active_user_id = mapped_column(
        BigInteger,
        Computed(
            "IF(status IN ('PREPARING','RUNNING'), user_id, NULL)", persisted=True
        ),
        unique=True,
    )
    __table_args__ = (
        UniqueConstraint("user_id", "client_message_id"),
        UniqueConstraint("request_id"),
        Index("ix_run_expire", "status", "active_until"),
    )
    status = mapped_column(String(20), nullable=False)
    active_until = mapped_column(DATETIME(fsp=3), nullable=False)
    started_at = mapped_column(DATETIME(fsp=3), nullable=False)
    finished_at = mapped_column(DATETIME(fsp=3), nullable=True)
    error_code = mapped_column(String(64), nullable=True)


class AiConversation(Base):
    __tablename__ = "ai_conversation"
    user_id = mapped_column(BigInteger, nullable=False)
    title = mapped_column(String(80), nullable=False)
    title_source = mapped_column(String(16), nullable=False)
    model_code = mapped_column(String(20), nullable=False)
    last_used_at = mapped_column(DATETIME(fsp=3), nullable=False)
    is_deleted = mapped_column(TINYINT, nullable=False)


class AiMessage(Base):
    __table_args__ = (
        UniqueConstraint("run_id", "seq_no"),
        Index("ix_message_display", "conversation_id", "visible", "id"),
    )
    visible = mapped_column(Boolean, default=False, nullable=False)
    protocol = mapped_column(JSON(none_as_null=True))
    __tablename__ = "ai_message"
    user_id = mapped_column(BigInteger, nullable=False)
    conversation_id = mapped_column(BigInteger, index=True)
    run_id = mapped_column(BigInteger, nullable=False)
    seq_no = mapped_column(BigInteger, nullable=False)
    role = mapped_column(String(16), nullable=False)
    content = mapped_column(LONGTEXT, nullable=False)
    call_id = mapped_column(String(36), nullable=True, unique=True)
    input_message_ids = mapped_column(JSON, nullable=True)
    model = mapped_column(String(128), nullable=True)
    request_params = mapped_column(JSON, nullable=True)
    details = mapped_column("metadata", JSON, nullable=True)
    provider = mapped_column(String(32), nullable=True)
    provider_request_id = mapped_column(String(255), nullable=True)
    input_tokens = mapped_column(BigInteger, nullable=True)
    output_tokens = mapped_column(BigInteger, nullable=True)
    cache_read_tokens = mapped_column(BigInteger, nullable=True)
    cache_write_tokens = mapped_column(BigInteger, nullable=True)
    reasoning_tokens = mapped_column(BigInteger, nullable=True)
    estimated_cost = mapped_column(DECIMAL(20, 10), nullable=True)
    actual_cost = mapped_column(DECIMAL(20, 10), nullable=True)
    currency = mapped_column(String(8), nullable=True)
    pricing_snapshot = mapped_column(JSON(none_as_null=True), nullable=True)
    thinking_content = mapped_column(LONGTEXT, nullable=True)
    thinking_duration_ms = mapped_column(BigInteger, nullable=True)
    finish_reason = mapped_column(String(64), nullable=True)
    status = mapped_column(String(20), nullable=False)
    started_at = mapped_column(DATETIME(fsp=3), nullable=False)
    completed_at = mapped_column(DATETIME(fsp=3), nullable=True)


class AiModelCall(Base):
    __tablename__ = "ai_model_call"
    __table_args__ = (UniqueConstraint("run_id", "call_no"),)
    run_id = mapped_column(BigInteger, nullable=False)
    assistant_message_id = mapped_column(BigInteger, nullable=False)
    call_id = mapped_column(String(36), nullable=False, unique=True)
    call_no = mapped_column(Integer, nullable=False)
    status = mapped_column(String(20), nullable=False)
    error_code = mapped_column(String(64))
    started_at = mapped_column(DATETIME(fsp=3), nullable=False)
    finished_at = mapped_column(DATETIME(fsp=3))
    provider = mapped_column(String(32))
    model = mapped_column(String(128))
    model_code = mapped_column(String(20))
    provider_request_id = mapped_column(String(255))
    finish_reason = mapped_column(String(64))
    input_tokens = mapped_column(BigInteger)
    output_tokens = mapped_column(BigInteger)
    cache_read_tokens = mapped_column(BigInteger)
    cache_write_tokens = mapped_column(BigInteger)
    reasoning_tokens = mapped_column(BigInteger)
    estimated_cost = mapped_column(DECIMAL(20, 10))
    actual_cost = mapped_column(DECIMAL(20, 10))
    currency = mapped_column(String(8))
    pricing_snapshot = mapped_column(JSON(none_as_null=True))
    detail = mapped_column(JSON(none_as_null=True))


class AiToolCall(Base):
    __tablename__ = "ai_tool_call"
    __table_args__ = (UniqueConstraint("model_call_id", "provider_tool_call_id"),)
    run_id = mapped_column(BigInteger, index=True, nullable=False)
    assistant_message_id = mapped_column(BigInteger, nullable=False)
    result_message_id = mapped_column(BigInteger, nullable=False, unique=True)
    tool_call_id = mapped_column(String(36), unique=True)
    provider_tool_call_id = mapped_column(
        String(255, collation="utf8mb4_bin"), nullable=False
    )
    model_call_id = mapped_column(String(36), nullable=False)
    tool_name = mapped_column(String(64), nullable=False)
    tool_index = mapped_column(Integer)
    arguments = mapped_column(JSON(none_as_null=True))
    result_summary = mapped_column(JSON(none_as_null=True))
    status = mapped_column(String(20), nullable=False)
    error_code = mapped_column(String(64))
    started_at = mapped_column(DATETIME(fsp=3))
    finished_at = mapped_column(DATETIME(fsp=3))
    duration_ms = mapped_column(BigInteger)
