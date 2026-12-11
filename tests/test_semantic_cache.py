import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

import numpy as np
import pytest
import pytest_asyncio
import redis.asyncio as redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.cache.semantic_cache import SemanticCache

pytestmark = pytest.mark.asyncio

MEANING = {
    "capital of France": [1.0, 0.0],
    "France's capital city": [0.99, 0.1],
    "borderline": [0.9, 0.4359],  # cosine 0.90 with "capital of France"
    "bake bread": [0.0, 1.0],
    "bread recipe": [0.05, 1.0],
}


def embed(text: str) -> np.ndarray:
    return np.array(MEANING[text])


@pytest.mark.parametrize("limit", [1, 2, 3])
async def test_embeddings_never_run_more_than_the_limit_at_once(limit: int) -> None:
    running = peak = 0
    lock = threading.Lock()

    def slow_embed(text: str) -> np.ndarray:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.03)
        with lock:
            running -= 1
        return np.array([1.0, 0.0])

    cache = SemanticCache(cast(redis.Redis, object()), slow_embed, max_embeddings=limit)

    await asyncio.gather(*(cache._vector(f"question {i}") for i in range(10)))

    assert peak == limit  # busy right up to the limit, never past it


@pytest_asyncio.fixture
async def make_cache(client: redis.Redis) -> AsyncIterator[Callable[..., SemanticCache]]:
    prefix = f"test-{uuid.uuid4().hex}"
    yield lambda **options: SemanticCache(client, embed, prefix=prefix, **options)
    async for key in client.scan_iter(f"{prefix}:*"):
        await client.delete(key)


async def test_similar_question_gets_the_stored_answer(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache()
    await cache.put("capital of France", "Paris")

    assert await cache.get("France's capital city") == "Paris"


async def test_unrelated_question_is_a_miss(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache()
    await cache.put("capital of France", "Paris")

    assert await cache.get("bake bread") is None


async def test_threshold_decides_borderline_matches(make_cache: Callable[..., SemanticCache]) -> None:
    await make_cache().put("capital of France", "Paris")

    assert await make_cache(threshold=0.92).get("borderline") is None
    assert await make_cache(threshold=0.85).get("borderline") == "Paris"


async def test_closest_entry_wins(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache()
    await cache.put("capital of France", "Paris")
    await cache.put("bake bread", "Use flour")

    assert await cache.get("bread recipe") == "Use flour"
    assert await cache.get("France's capital city") == "Paris"


async def test_expired_entry_is_skipped(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache(ttl_s=1)
    await cache.put("capital of France", "Paris")
    await asyncio.sleep(1.2)

    assert await cache.get("capital of France") is None


async def test_slow_embedding_does_not_block_other_requests(client: redis.Redis) -> None:
    def slow_embed(text: str) -> np.ndarray:
        time.sleep(0.3)
        return np.array([1.0, 0.0])

    cache = SemanticCache(client, slow_embed, prefix=f"test-{uuid.uuid4().hex}")
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    task = asyncio.create_task(ticker())
    await cache.get("anything")
    task.cancel()

    assert ticks >= 3


class BrokenRedis:
    def pipeline(self) -> Any:
        raise RedisConnectionError("down")

    def __getattr__(self, name: str) -> Any:
        async def fail(*args: Any, **kwargs: Any) -> None:
            raise RedisConnectionError("down")

        return fail


async def test_redis_failure_is_a_miss_and_never_raises() -> None:
    cache = SemanticCache(cast(redis.Redis, BrokenRedis()), embed)

    assert await cache.get("capital of France") is None
    await cache.put("capital of France", "Paris")
