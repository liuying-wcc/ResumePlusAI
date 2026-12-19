from sqlalchemy import BigInteger, Integer, String, CHAR, JSON
from sqlalchemy.dialects.mysql import LONGTEXT, DATETIME, TINYINT
from sqlalchemy.orm import mapped_column

from ..database.base import Base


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
