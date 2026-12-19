from datetime import datetime, UTC

from sqlalchemy import BigInteger
from sqlalchemy.dialects.mysql import DATETIME
from sqlalchemy.orm import DeclarativeBase, mapped_column


def now():
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    id = mapped_column(BigInteger, primary_key=True)
    created_at = mapped_column(DATETIME(fsp=3), default=now)
    updated_at = mapped_column(DATETIME(fsp=3), default=now, onupdate=now)
