import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.providers.gemini import stream_gemini
from app.providers.groq import stream_groq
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
    async with httpx.AsyncClient(timeout=timeout) as client:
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


@app.post("/v1/chat/completions")
async def chat(body: ChatCompletionRequest, request: Request) -> StreamingResponse:
    if not body.stream:
        raise HTTPException(400, "Only stream=true is supported")
    s = get_settings()
    if body.model == "gemini":
        provider, stream, model = "gemini", stream_gemini, s.gemini_simple_model
    else:
        provider, stream, model = "groq", stream_groq, s.groq_simple_model
    key = request.app.state.balancers[provider].next().key.get_secret_value()
    chunks = stream(request.app.state.client, key, model, body)

    try:
        first = await anext(chunks)
    except httpx.TimeoutException as error:
        raise HTTPException(504, "Provider timed out") from error
    except httpx.HTTPStatusError as error:
        status = 429 if error.response.status_code == 429 else 502
        raise HTTPException(status, "Provider rejected the request") from error
    except (httpx.HTTPError, StopAsyncIteration) as error:
        raise HTTPException(502, "Provider unavailable") from error
    return StreamingResponse(to_sse(first, chunks), media_type="text/event-stream")
