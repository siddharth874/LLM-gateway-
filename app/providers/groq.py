import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.schemas.openai import ChatCompletionRequest

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
logger = logging.getLogger(__name__)


async def stream_groq(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    request: ChatCompletionRequest,
) -> AsyncGenerator[dict[str, Any], None]:
    payload = request.model_dump(exclude_none=True) | {"model": model, "stream": True}
    headers = {"Authorization": f"Bearer {api_key}"}

    async with client.stream("POST", GROQ_URL, json=payload, headers=headers) as reply:
        reply.raise_for_status()
        async for line in reply.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                return
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                logger.warning("Skipped a malformed Groq chunk")
