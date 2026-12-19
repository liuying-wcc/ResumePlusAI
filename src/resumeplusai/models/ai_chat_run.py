from sqlalchemy import BigInteger, Integer, String, CHAR, JSON
from sqlalchemy.dialects.mysql import LONGTEXT, DATETIME, TINYINT
from sqlalchemy.orm import mapped_column

from ..database.base import Base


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
