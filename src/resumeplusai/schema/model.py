from sqlalchemy import (
    CHAR,
    DECIMAL,
    JSON,
    BigInteger,
    Boolean,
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


class AiChatRun(Base):
    __tablename__ = "ai_chat_run"
    user_id = mapped_column(BigInteger, nullable=False)
    conversation_id = mapped_column(BigInteger, nullable=False)
    request_id = mapped_column(String(36), nullable=False)
    client_message_id = mapped_column(String(80), nullable=False)
    request_hash = mapped_column(CHAR(64), nullable=False)
    model_code = mapped_column(String(20), nullable=False)
    user_message_id = mapped_column(BigInteger, nullable=True)
    final_message_id = mapped_column(BigInteger, nullable=True)
    context_message_ids = mapped_column(JSON, nullable=True)
    status = mapped_column(String(20), nullable=False)
    active_until = mapped_column(DATETIME(fsp=3), nullable=False)
    started_at = mapped_column(DATETIME(fsp=3), nullable=False)
    finished_at = mapped_column(DATETIME(fsp=3), nullable=True)
    error_code = mapped_column(String(64), nullable=True)


class AiConversation(Base):
    __tablename__ = "ai_conversation"
    user_id = mapped_column(BigInteger, nullable=False)
    resume_id = mapped_column(BigInteger, nullable=False)
    title = mapped_column(String(80), nullable=False)
    title_source = mapped_column(String(16), nullable=False)
    model_code = mapped_column(String(20), nullable=False)
    next_seq = mapped_column(BigInteger, nullable=False)
    last_used_at = mapped_column(DATETIME(fsp=3), nullable=False)
    is_deleted = mapped_column(TINYINT, nullable=False)


class AiMessage(Base):
    __tablename__ = "ai_message"
    user_id = mapped_column(BigInteger, nullable=False)
    conversation_id = mapped_column(BigInteger, nullable=False)
    chat_run_id = mapped_column(BigInteger, nullable=False)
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


class ResumeVersion(Base):
    __tablename__ = "resume_version"
    __table_args__ = (
        UniqueConstraint("resume_id", "version_no"),
        Index("ix_version_conversation_adopted", "conversation_id", "is_adopted"),
    )
    conversation_id = mapped_column(BigInteger, nullable=True)
    # NULL means the pre-migration adoption status is unknown. Never purge it.
    is_adopted = mapped_column(Boolean, nullable=True)
    adopted_at = mapped_column(DATETIME(fsp=3), nullable=True)
    resume_id = mapped_column(BigInteger, nullable=False)
    user_id = mapped_column(BigInteger, nullable=False)
    version_no = mapped_column(Integer, nullable=False)
    request_id = mapped_column(String(36), nullable=False, unique=True)
    document_json = mapped_column(JSON, nullable=False)
    base_hash = mapped_column(CHAR(64), nullable=False)
    summary = mapped_column(String(120), nullable=False)
