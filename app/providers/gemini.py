import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.schemas.openai import ChatCompletionRequest

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
FINISH_REASONS = {"STOP": "stop", "MAX_TOKENS": "length"}
logger = logging.getLogger(__name__)


def to_gemini(request: ChatCompletionRequest) -> dict[str, Any]:
    system = [{"text": m.content} for m in request.messages if m.role == "system"]
    contents = [
        {
            "role": "model" if m.role == "assistant" else "user",
            "parts": [{"text": m.content}],
        }
        for m in request.messages
        if m.role != "system"
    ]
    config = {"temperature": request.temperature, "maxOutputTokens": request.max_tokens}

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {k: v for k, v in config.items() if v is not None},
    }
    if system:
        payload["systemInstruction"] = {"parts": system}
    return payload


async def stream_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    request: ChatCompletionRequest,
) -> AsyncGenerator[dict[str, Any], None]:
    url = f"{GEMINI_URL}/{model}:streamGenerateContent?alt=sse"
    headers = {"x-goog-api-key": api_key}

    async with client.stream("POST", url, json=to_gemini(request), headers=headers) as reply:
        reply.raise_for_status()
        async for line in reply.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                candidate = json.loads(line.removeprefix("data:"))["candidates"][0]
            except (ValueError, KeyError, IndexError, TypeError):
                logger.warning("Skipped an unusable Gemini chunk")
                continue
            parts = candidate.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            reason = candidate.get("finishReason")
            finish = FINISH_REASONS.get(reason, "content_filter") if reason else None
            yield {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}
