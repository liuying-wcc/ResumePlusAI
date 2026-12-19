from sqlalchemy import BigInteger, DECIMAL, String, JSON
from sqlalchemy.dialects.mysql import LONGTEXT, DATETIME
from sqlalchemy.orm import mapped_column

from ..database.base import Base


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
