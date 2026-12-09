import asyncio
import uuid
from typing import Any, cast

import pytest
import redis.asyncio as redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.circuit_breaker import CircuitBreaker

pytestmark = pytest.mark.asyncio


def new_provider() -> str:
    return f"test-{uuid.uuid4().hex}"


async def trip(breaker: CircuitBreaker, provider: str, times: int) -> None:
    for _ in range(times):
        await breaker.record_failure(provider)


async def test_healthy_provider_is_allowed(client: redis.Redis) -> None:
    assert await CircuitBreaker(client).allow(new_provider()) is True


async def test_circuit_opens_only_at_the_threshold(client: redis.Redis) -> None:
    breaker, provider = CircuitBreaker(client, threshold=3), new_provider()

    await trip(breaker, provider, 2)
    assert await breaker.allow(provider) is True
    await trip(breaker, provider, 1)
    assert await breaker.allow(provider) is False


async def test_one_provider_failing_does_not_block_another(client: redis.Redis) -> None:
    breaker, broken, healthy = CircuitBreaker(client, threshold=1), new_provider(), new_provider()

    await trip(breaker, broken, 1)

    assert await breaker.allow(broken) is False
    assert await breaker.allow(healthy) is True


async def test_half_open_allows_exactly_one_probe(client: redis.Redis) -> None:
    breaker, provider = CircuitBreaker(client, threshold=1, cooldown_s=1), new_provider()
    await trip(breaker, provider, 1)
    await asyncio.sleep(1.2)

    assert await breaker.allow(provider) is True
    assert await breaker.allow(provider) is False


async def test_failed_probe_reopens_and_successful_probe_closes(client: redis.Redis) -> None:
    breaker, provider = CircuitBreaker(client, threshold=1, cooldown_s=1), new_provider()
    await trip(breaker, provider, 1)
    await asyncio.sleep(1.2)

    assert await breaker.allow(provider) is True
    await breaker.record_failure(provider)
    assert await breaker.allow(provider) is False

    await asyncio.sleep(1.2)
    assert await breaker.allow(provider) is True
    await breaker.record_success(provider)
    assert [await breaker.allow(provider) for _ in range(3)] == [True, True, True]


class BrokenRedis:
    def __getattr__(self, name: str) -> Any:
        async def fail(*args: Any, **kwargs: Any) -> None:
            raise RedisConnectionError("down")

        return fail


async def test_redis_failure_allows_requests_and_never_raises() -> None:
    breaker = CircuitBreaker(cast(redis.Redis, BrokenRedis()))

    assert await breaker.allow("groq") is True
    await breaker.record_failure("groq")
    await breaker.record_success("groq")
