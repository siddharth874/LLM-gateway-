import asyncpg
import httpx
import pytest
from fastapi import Depends, FastAPI

from app.core.auth import authenticate, hash_key

pytestmark = pytest.mark.asyncio

ROWS = {
    hash_key("gw-live-good"): {"owner": "alice", "budget_usd": 5, "spent_usd": 1},
    hash_key("gw-live-broke"): {"owner": "bob", "budget_usd": 5, "spent_usd": 5},
}


class FakeDB:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.seen: list[str] = []

    async def fetchrow(self, sql: str, key_hash: str) -> dict[str, object] | None:
        self.seen.append(key_hash)
        if self.error:
            raise self.error
        return ROWS.get(key_hash)


async def call(db: FakeDB, key: str | None) -> httpx.Response:
    app = FastAPI()
    app.state.db = db

    @app.get("/whoami")
    async def whoami(owner: str = Depends(authenticate)) -> dict[str, str]:
        return {"owner": owner}

    headers = {"Authorization": f"Bearer {key}"} if key else {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.get("/whoami", headers=headers)


async def test_valid_key_returns_owner_and_database_sees_only_the_hash() -> None:
    db = FakeDB()

    reply = await call(db, "gw-live-good")

    assert reply.status_code == 200
    assert reply.json() == {"owner": "alice"}
    assert db.seen == [hash_key("gw-live-good")]


async def test_spent_budget_is_refused_with_402() -> None:
    assert (await call(FakeDB(), "gw-live-broke")).status_code == 402


async def test_unknown_key_is_refused_with_401() -> None:
    assert (await call(FakeDB(), "gw-live-wrong")).status_code == 401


@pytest.mark.parametrize("key", [None, "nonsense"])
async def test_missing_or_malformed_key_never_reaches_the_database(key: str | None) -> None:
    db = FakeDB()

    assert (await call(db, key)).status_code == 401
    assert db.seen == []


@pytest.mark.parametrize("error", [OSError("down"), asyncpg.PostgresError("down")])
async def test_database_failure_denies_access_with_503(error: Exception) -> None:
    assert (await call(FakeDB(error), "gw-live-good")).status_code == 503
