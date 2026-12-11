import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from app.cache.embedder import load_embedder
from app.cache.semantic_cache import SemanticCache
from app.config import get_settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.guardrails import looks_like_injection, redact
from app.providers.gemini import stream_gemini
from app.providers.groq import stream_groq
from app.router.classifier import ComplexityRouter
from app.router.load_balancer import WeightedRoundRobin
from app.schemas.openai import ChatCompletionRequest
from app.telemetry import metrics
from app.telemetry.cost import cheapest_cost, connect_ledger, estimate_cost, record_cost


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    timeout = httpx.Timeout(
        settings.read_timeout_seconds, connect=settings.connect_timeout_seconds
    )
    app.state.balancers = {
        "groq": WeightedRoundRobin(settings.groq_api_keys),
        "gemini": WeightedRoundRobin(settings.gemini_api_keys),
    }
    store = redis.Redis.from_url(
        settings.redis_url.get_secret_value(), socket_connect_timeout=0.25, socket_timeout=0.25
    )
    app.state.breaker = CircuitBreaker(store)
    app.state.router = ComplexityRouter()
    embed = await asyncio.to_thread(load_embedder)  # the first run downloads the model
    app.state.cache = (
        SemanticCache(store, embed, threshold=settings.cache_threshold) if embed else None
    )
    db = await connect_ledger(settings.database_url.get_secret_value())
    app.state.db = db
    try:
        async with store, httpx.AsyncClient(timeout=timeout) as client:
            app.state.client = client
            yield
    finally:
        if db:
            await db.close()


app = FastAPI(lifespan=lifespan)


def delta_text(chunk: dict[str, Any]) -> str:
    choices = chunk.get("choices") or [{}]
    return choices[0].get("delta", {}).get("content") or ""


async def replay(answer: str) -> AsyncIterator[str]:
    chunk = {"choices": [{"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}]}
    yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"


async def to_sse(
    first: dict[str, Any],
    chunks: AsyncGenerator[dict[str, Any], None],
    on_done: Callable[[str], Awaitable[None]] | None = None,
) -> AsyncIterator[str]:
    parts = [delta_text(first)]
    try:
        yield f"data: {json.dumps(first)}\n\n"
        async for chunk in chunks:
            parts.append(delta_text(chunk))
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"
        if on_done and (answer := "".join(parts)):  # only reached when the stream finished
            await on_done(answer)
    except httpx.HTTPError:
        yield 'data: {"error": {"message": "Provider stream failed"}}\n\n'
    finally:
        await chunks.aclose()


PROVIDERS = {"groq": stream_groq, "gemini": stream_gemini}


def failure_status(error: Exception) -> int:
    if isinstance(error, httpx.TimeoutException):
        return 504
    if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 429:
        return 429
    return 502


def should_fall_back(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return True  # timeouts, dropped connections, empty replies


@app.post("/v1/chat/completions")
async def chat(body: ChatCompletionRequest, request: Request) -> StreamingResponse:
    start = time.perf_counter()
    if not body.stream:
        raise HTTPException(400, "Only stream=true is supported")
    if any(m.role == "user" and looks_like_injection(m.content) for m in body.messages):
        raise HTTPException(400, "Prompt rejected by guardrails")
    clean = [m.model_copy(update={"content": redact(m.content)}) for m in body.messages]
    body = body.model_copy(update={"messages": clean})
    state, settings = request.app.state, get_settings()
    prompt = next((m.content for m in reversed(clean) if m.role == "user"), "")
    # Only single-message chats are cached: with history, the same words can need a new answer.
    cache = state.cache if len(clean) == 1 else None
    if cache:
        hit = await cache.get(prompt)
        metrics.CACHE_LOOKUPS.labels("hit" if hit is not None else "miss").inc()
        if hit is not None:
            saved = cheapest_cost(prompt, hit)
            metrics.REQUESTS.labels("cache", "none", "cache_hit").inc()
            metrics.COST_SAVED_USD.inc(saved)
            await record_cost(state.db, "cache", "cache", 0.0, saved)
            return StreamingResponse(replay(hit), media_type="text/event-stream")
    sent = " ".join(m.content for m in clean)  # everything the provider is billed for
    tier = state.router.classify(prompt)  # "simple" or "complex"
    order = ["gemini", "groq"] if body.model == "gemini" else ["groq", "gemini"]
    status = 503  # stays 503 if every provider's circuit is open

    for provider in order:
        if not await state.breaker.allow(provider):
            continue
        model = getattr(settings, f"{provider}_{tier}_model")
        key = state.balancers[provider].next().key.get_secret_value()
        chunks = PROVIDERS[provider](state.client, key, model, body)
        try:
            first = await anext(chunks)
        except (httpx.HTTPError, StopAsyncIteration) as error:
            if not should_fall_back(error):
                metrics.REQUESTS.labels(provider, tier, "failed").inc()
                raise HTTPException(502, "Provider rejected the request") from error
            status = failure_status(error)
            await state.breaker.record_failure(provider)
            metrics.FALLBACKS.labels(provider).inc()
            continue
        await state.breaker.record_success(provider)
        metrics.TIME_TO_FIRST_TOKEN.labels(provider).observe(time.perf_counter() - start)
        metrics.REQUESTS.labels(provider, tier, "served").inc()

        async def finish(answer: str) -> None:  # runs only after the stream ended cleanly
            await record_cost(state.db, provider, model, estimate_cost(model, sent, answer), 0.0)
            if cache:
                await cache.put(prompt, answer)

        return StreamingResponse(to_sse(first, chunks, finish), media_type="text/event-stream")
    metrics.REQUESTS.labels("none", tier, "failed").inc()
    raise HTTPException(status, "No provider could answer")


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    body, content_type = metrics.render()
    return Response(body, media_type=content_type)
