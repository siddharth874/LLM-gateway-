import asyncio
import uuid
from typing import Any, cast

import pytest
import redis.asyncio as redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.rate_limiter import allow_request

pytestmark = pytest.mark.asyncio


def new_owner() -> str:
    return f"test-{uuid.uuid4().hex}"


async def test_requests_over_the_limit_are_refused(client: redis.Redis) -> None:
    owner = new_owner()

    results = [await allow_request(client, owner, 3, 1000) for _ in range(5)]

    assert results == [True, True, True, False, False]


async def test_users_are_counted_separately(client: redis.Redis) -> None:
    busy, quiet = new_owner(), new_owner()
    await allow_request(client, busy, 1, 1000)

    assert await allow_request(client, busy, 1, 1000) is False
    assert await allow_request(client, quiet, 1, 1000) is True


async def test_old_requests_leave_the_window(client: redis.Redis) -> None:
    owner = new_owner()

    assert await allow_request(client, owner, 1, 300) is True
    assert await allow_request(client, owner, 1, 300) is False
    await asyncio.sleep(0.4)
    assert await allow_request(client, owner, 1, 300) is True


class BrokenRedis:
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def eval(self, *args: Any) -> int:
        raise self.error


@pytest.mark.parametrize("error", [RedisConnectionError("down"), OSError("down")])
async def test_redis_failure_allows_the_request(error: Exception) -> None:
    broken = cast(redis.Redis, BrokenRedis(error))

    assert await allow_request(broken, new_owner(), 1) is True
