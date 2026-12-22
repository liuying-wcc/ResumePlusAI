from sqlalchemy import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from ..core.settings import settings

engine = create_async_engine(
    URL.create(
        "mysql+asyncmy",
        username=settings.db_username,
        password=settings.db_password.get_secret_value(),
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
        query={"charset": "utf8mb4"},
    ),
    pool_size=settings.db_pool_size,
    connect_args={"server_public_key": settings.db_server_public_key.read_bytes()}
    if settings.db_server_public_key
    else {},
    max_overflow=settings.db_max_overflow,
    pool_recycle=settings.db_pool_recycle,
    pool_pre_ping=True,
    hide_parameters=True,
    isolation_level="READ COMMITTED",
)

Session = async_sessionmaker(engine, expire_on_commit=False)
