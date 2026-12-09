import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.guardrails import looks_like_injection, redact
from app.providers.gemini import stream_gemini
from app.providers.groq import stream_groq
from app.router.classifier import ComplexityRouter
from app.router.load_balancer import WeightedRoundRobin
from app.schemas.openai import ChatCompletionRequest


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
    cache = redis.Redis.from_url(
        settings.redis_url.get_secret_value(), socket_connect_timeout=0.25, socket_timeout=0.25
    )
    app.state.breaker = CircuitBreaker(cache)
    app.state.router = ComplexityRouter()
    async with cache, httpx.AsyncClient(timeout=timeout) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


async def to_sse(
    first: dict[str, Any], chunks: AsyncGenerator[dict[str, Any], None]
) -> AsyncIterator[str]:
    try:
        yield f"data: {json.dumps(first)}\n\n"
        async for chunk in chunks:
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"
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
    if not body.stream:
        raise HTTPException(400, "Only stream=true is supported")
    if any(m.role == "user" and looks_like_injection(m.content) for m in body.messages):
        raise HTTPException(400, "Prompt rejected by guardrails")
    clean = [m.model_copy(update={"content": redact(m.content)}) for m in body.messages]
    body = body.model_copy(update={"messages": clean})
    state, settings = request.app.state, get_settings()
    prompt = next((m.content for m in reversed(clean) if m.role == "user"), "")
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
                raise HTTPException(502, "Provider rejected the request") from error
            status = failure_status(error)
            await state.breaker.record_failure(provider)
            continue
        await state.breaker.record_success(provider)
        return StreamingResponse(to_sse(first, chunks), media_type="text/event-stream")
    raise HTTPException(status, "No provider could answer")
