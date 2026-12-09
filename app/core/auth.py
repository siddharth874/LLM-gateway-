import hashlib

import asyncpg
from fastapi import HTTPException, Request

KEY_PREFIX = "gw-live-"
LOOKUP_SQL = (
    "SELECT owner, budget_usd, spent_usd FROM api_keys "
    "WHERE key_hash = $1 AND active"
)


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


async def authenticate(request: Request) -> str:
    header = request.headers.get("authorization", "")
    raw_key = header.removeprefix("Bearer ").strip()
    if not raw_key.startswith(KEY_PREFIX):
        raise HTTPException(401, "Missing or malformed API key")

    try:
        row = await request.app.state.db.fetchrow(LOOKUP_SQL, hash_key(raw_key))
    except (asyncpg.PostgresError, OSError) as error:
        raise HTTPException(503, "Authentication is unavailable") from error

    if row is None:
        raise HTTPException(401, "Invalid API key")
    if row["spent_usd"] >= row["budget_usd"]:
        raise HTTPException(402, "Budget exhausted")
    return str(row["owner"])
