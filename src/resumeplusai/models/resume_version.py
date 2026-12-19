from sqlalchemy import BigInteger, Integer, String, CHAR, JSON, UniqueConstraint, Index, Boolean
from sqlalchemy.dialects.mysql import DATETIME
from sqlalchemy.orm import mapped_column

from ..database.base import Base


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
