from collections.abc import AsyncGenerator, Callable
from typing import Any

import httpx
import pytest

import app.main as main
from app.config import Settings

pytestmark = pytest.mark.asyncio
ASK = {"model": "groq", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
REPLY = 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: oops\n\ndata: [DONE]\n\n'


@pytest.fixture(autouse=True)
def example_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "get_settings", lambda: Settings(_env_file=".env.example"))


async def ask(
    provider: Callable[[httpx.Request], httpx.Response], times: int = 1
) -> httpx.Response:
    fake = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    gateway = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t")
    async with main.lifespan(main.app), gateway, fake:
        main.app.state.client = fake
        for _ in range(times):
            reply = await gateway.post("/v1/chat/completions", json=ASK)
    return reply


async def test_reply_is_streamed_and_bad_chunk_skipped() -> None:
    reply = await ask(lambda request: httpx.Response(200, text=REPLY))

    assert reply.status_code == 200
    assert '"Hi"' in reply.text and "oops" not in reply.text
    assert reply.text.endswith("data: [DONE]\n\n")


async def test_requests_use_keys_by_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = [{"key": "A", "weight": 3}, {"key": "B", "weight": 1}]
    settings = Settings(_env_file=".env.example", groq_api_keys=keys)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    used: list[str] = []

    def provider(request: httpx.Request) -> httpx.Response:
        used.append(request.headers["authorization"])
        return httpx.Response(200, text=REPLY)

    await ask(provider, times=4)

    assert used == ["Bearer A", "Bearer A", "Bearer B", "Bearer A"]


async def test_provider_429_is_passed_on() -> None:
    reply = await ask(lambda request: httpx.Response(429))

    assert reply.status_code == 429


async def test_provider_timeout_becomes_504() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    assert (await ask(slow)).status_code == 504


async def test_client_disconnect_closes_provider_stream() -> None:
    closed = False

    async def provider() -> AsyncGenerator[dict[str, Any], None]:
        nonlocal closed
        try:
            yield {"n": 2}
            yield {"n": 3}
        finally:
            closed = True

    stream = main.to_sse({"n": 1}, provider())
    await anext(stream)
    await anext(stream)
    await stream.aclose()

    assert closed
