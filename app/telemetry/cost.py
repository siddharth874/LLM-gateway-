import logging

import asyncpg

logger = logging.getLogger(__name__)

# shortcut: DOUBLE PRECISION is fine for estimates; use NUMERIC and Decimal for real billing.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cost_ledger (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    owner TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    cost_usd DOUBLE PRECISION NOT NULL,
    saved_usd DOUBLE PRECISION NOT NULL
)"""
RECORD_SQL = (
    "INSERT INTO cost_ledger (owner, provider, model, cost_usd, saved_usd) "
    "VALUES ($1, $2, $3, $4, $5)"
)

# USD per million tokens as (input, output). UNVERIFIED placeholders: compare every
# line with the provider's pricing page before trusting any dollar figure.
PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.30, 2.50),
}


def estimate_tokens(text: str) -> int:
    # shortcut: about 4 characters per token holds for English only; use a real
    # tokenizer, or the provider's usage field, when exact bills matter.
    return len(text) // 4


def estimate_cost(model: str, prompt: str, answer: str) -> float:
    if model not in PRICES:
        logger.warning("No price for model %s, counting it as free", model)
        return 0.0
    price_in, price_out = PRICES[model]
    return (estimate_tokens(prompt) * price_in + estimate_tokens(answer) * price_out) / 1_000_000


def cheapest_cost(prompt: str, answer: str) -> float:
    """What a cache hit saved, at least: the cheapest model could have answered."""
    return min(estimate_cost(model, prompt, answer) for model in PRICES)


async def connect_ledger(dsn: str) -> asyncpg.Pool | None:
    """Open the pool and make sure the table exists; None means the ledger stays off."""
    pool = None
    try:
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=5, timeout=2)
        await pool.execute(SCHEMA_SQL)
        return pool
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError):  # includes timeouts
        if pool:
            await pool.close()
        logger.warning("Postgres unavailable, cost ledger disabled")
        return None


async def record_cost(
    db: asyncpg.Pool | None,
    provider: str,
    model: str,
    cost_usd: float,
    saved_usd: float,
    owner: str = "anonymous",
) -> None:
    if db is None:  # no database configured: the ledger is simply off
        return
    try:
        await db.execute(RECORD_SQL, owner, provider, model, cost_usd, saved_usd)
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
        logger.warning("Cost ledger unavailable, request not recorded")  # never fail the user
