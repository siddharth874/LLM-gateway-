from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
import redis.asyncio as redis
from redis.exceptions import RedisError


@pytest_asyncio.fixture
async def client() -> AsyncIterator[redis.Redis]:
    conn = redis.Redis(host="127.0.0.1", socket_connect_timeout=1)
    try:
        await conn.ping()
    except (RedisError, OSError):
        await conn.aclose()
        pytest.skip("Redis is not running")
    yield conn
    await conn.aclose()
