"""Gateway-overhead benchmark.

A mock provider answers instantly, so these numbers are what the gateway itself adds
(guardrails, routing, cache, streaming, metrics). They exclude real network and model time.

Run:  python -m scripts.benchmark
"""

import asyncio
import math
import time
from typing import Any

import httpx
import redis.asyncio as redis

import app.main as gateway_app
from app.config import Settings

URL = "/v1/chat/completions"
REPLY = (
    'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":" world"}}]}\n\ndata: [DONE]\n\n'
)


class AlwaysAllow:
    async def allow(self, provider: str) -> bool:
        return True

    async def record_failure(self, provider: str) -> None: ...

    async def record_success(self, provider: str) -> None: ...


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile: the smallest value that covers pct% of the samples."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


async def run(gateway: Any, prompts: list[str], concurrency: int) -> tuple[list[float], float]:
    gate = asyncio.Semaphore(concurrency)
    latencies: list[float] = []

    async def one(prompt: str) -> None:
        async with gate:
            begin = time.perf_counter()
            body = {"model": "groq", "stream": True, "messages": [{"role": "user", "content": prompt}]}
            reply = await gateway.post(URL, json=body)
            if reply.status_code != 200:
                raise RuntimeError(f"unexpected status {reply.status_code}")
            latencies.append((time.perf_counter() - begin) * 1000)

    wall = time.perf_counter()
    await asyncio.gather(*(one(prompt) for prompt in prompts))
    return latencies, time.perf_counter() - wall


def show(name: str, latencies: list[float], wall: float, concurrency: int) -> None:
    p50, p95, p99 = (percentile(latencies, pct) for pct in (50, 95, 99))
    print(
        f"{name:<16} {len(latencies)} requests, concurrency {concurrency}: "
        f"{len(latencies) / wall:5.0f} req/s | p50 {p50:6.1f} ms  p95 {p95:6.1f} ms  p99 {p99:6.1f} ms"
    )


async def redis_is_up() -> bool:
    client = redis.Redis(host="127.0.0.1", socket_connect_timeout=1)
    try:
        await asyncio.wait_for(client.ping(), 3)
        return True
    except (redis.RedisError, OSError, asyncio.TimeoutError):
        return False
    finally:
        await client.aclose()


async def main(total: int = 300, concurrency: int = 20) -> None:
    gateway_app.get_settings = lambda: Settings(_env_file=".env.example")  # no real keys needed
    mock = httpx.MockTransport(lambda request: httpx.Response(200, text=REPLY))
    provider = httpx.AsyncClient(transport=mock)
    asgi = httpx.ASGITransport(app=gateway_app.app)
    gateway = httpx.AsyncClient(transport=asgi, base_url="http://bench")
    async with gateway_app.lifespan(gateway_app.app), gateway, provider:
        state = gateway_app.app.state
        state.client = provider
        if not await redis_is_up():
            state.breaker, state.cache = AlwaysAllow(), None
            print("Redis is down: circuit breaker and cache bypassed for this run.")
        print(f"cache: {'on' if state.cache else 'off'} | router: real model | provider: mock\n")

        unique = [f"Explain topic number {i} in a few sentences." for i in range(total)]
        show("provider, alone", *await run(gateway, unique[:100], 1), 1)  # no queueing
        show("provider, busy", *await run(gateway, unique, concurrency), concurrency)
        if state.cache:
            await run(gateway, ["What is the capital of France?"], 1)  # seed the cache
            same = ["What is the capital of France?"] * total
            show("cache-hit path", *await run(gateway, same, concurrency), concurrency)


if __name__ == "__main__":
    asyncio.run(main())
