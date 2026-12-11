import asyncpg
import pytest
from prometheus_client import REGISTRY as DEFAULT_REGISTRY

from app.config import Settings
from app.telemetry import metrics
from app.telemetry.cost import (
    PRICES,
    RECORD_SQL,
    SCHEMA_SQL,
    cheapest_cost,
    connect_ledger,
    estimate_cost,
    estimate_tokens,
    record_cost,
)

MODEL = "openai/gpt-oss-20b"


class FakeDb:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    async def execute(self, sql: str, *args: object) -> None:
        if self.error:
            raise self.error
        self.calls.append((sql, args))


def value(name: str, **labels: str) -> float:
    return metrics.REGISTRY.get_sample_value(name, labels) or 0.0


def test_counter_goes_up_by_one_per_event() -> None:
    labels = {"provider": "groq", "tier": "simple", "outcome": "served"}
    before = value("gateway_requests_total", **labels)

    metrics.REQUESTS.labels(**labels).inc()
    metrics.REQUESTS.labels(**labels).inc()

    assert value("gateway_requests_total", **labels) == before + 2


def test_different_labels_are_counted_separately() -> None:
    before = value("gateway_cache_lookups_total", result="miss")

    metrics.CACHE_LOOKUPS.labels("hit").inc()

    assert value("gateway_cache_lookups_total", result="miss") == before


def test_counter_refuses_to_go_down() -> None:
    with pytest.raises(ValueError):
        metrics.COST_SAVED_USD.inc(-1)


def test_wrong_number_of_labels_is_rejected() -> None:
    with pytest.raises(ValueError):
        metrics.REQUESTS.labels("groq")


def test_histogram_sorts_a_wait_into_the_right_buckets() -> None:
    metrics.TIME_TO_FIRST_TOKEN.labels("bucket-test").observe(0.3)
    bucket = "gateway_time_to_first_token_seconds_bucket"

    assert value(bucket, provider="bucket-test", le="0.25") == 0  # 0.3 s is not that fast
    assert value(bucket, provider="bucket-test", le="0.5") == 1
    assert value("gateway_time_to_first_token_seconds_sum", provider="bucket-test") == 0.3


def test_render_produces_prometheus_text() -> None:
    metrics.CACHE_LOOKUPS.labels("hit").inc()

    body, content_type = metrics.render()

    assert content_type.startswith("text/plain")
    assert b'gateway_cache_lookups_total{result="hit"}' in body


def test_gateway_metrics_stay_out_of_the_global_registry() -> None:
    metrics.CACHE_LOOKUPS.labels("hit").inc()

    assert DEFAULT_REGISTRY.get_sample_value("gateway_cache_lookups_total", {"result": "hit"}) is None


@pytest.mark.parametrize(("characters", "tokens"), [(0, 0), (3, 0), (4, 1), (400, 100)])
def test_token_estimate_is_four_characters_per_token(characters: int, tokens: int) -> None:
    assert estimate_tokens("a" * characters) == tokens


def test_cost_matches_a_hand_calculation() -> None:
    # 100 tokens in and 500 out: (100 * 0.075 + 500 * 0.30) / 1,000,000
    assert estimate_cost(MODEL, "x" * 400, "y" * 2000) == pytest.approx(0.0001575)


def test_longer_answers_cost_more() -> None:
    assert estimate_cost(MODEL, "hi", "a" * 4000) > estimate_cost(MODEL, "hi", "a" * 40)


def test_empty_text_costs_nothing() -> None:
    assert estimate_cost(MODEL, "", "") == 0.0


def test_unknown_model_counts_as_free_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        assert estimate_cost("made-up-model", "x" * 400, "y" * 400) == 0.0

    assert "No price for model made-up-model" in caplog.text


def test_every_configured_model_has_a_price() -> None:
    settings = Settings(_env_file=".env.example")
    configured = {
        settings.groq_simple_model,
        settings.groq_complex_model,
        settings.gemini_simple_model,
        settings.gemini_complex_model,
    }

    assert configured <= PRICES.keys()


def test_cheapest_cost_is_the_floor_for_every_model() -> None:
    prompt, answer = "x" * 400, "y" * 2000
    floor = cheapest_cost(prompt, answer)

    assert all(floor <= estimate_cost(model, prompt, answer) for model in PRICES)
    assert floor in {estimate_cost(model, prompt, answer) for model in PRICES}


@pytest.mark.asyncio
async def test_ledger_writes_one_row_with_the_right_values() -> None:
    db = FakeDb()

    await record_cost(db, "groq", MODEL, 0.0001575, 0.0)

    sql, args = db.calls[0]
    assert sql == RECORD_SQL and len(db.calls) == 1
    assert args == ("anonymous", "groq", MODEL, 0.0001575, 0.0)
    assert len(args) == RECORD_SQL.count("$")  # one value for every blank in the SQL


@pytest.mark.asyncio
async def test_cache_hit_row_records_the_savings_and_the_owner() -> None:
    db = FakeDb()

    await record_cost(db, "cache", "cache", 0.0, 0.002, owner="alice")

    assert db.calls[0][1] == ("alice", "cache", "cache", 0.0, 0.002)


@pytest.mark.asyncio
async def test_no_database_means_the_ledger_is_off() -> None:
    assert await record_cost(None, "groq", MODEL, 0.1, 0.0) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [OSError("down"), asyncpg.PostgresError("down"), asyncpg.InterfaceError("closed")]
)
async def test_database_failure_never_breaks_the_request(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        await record_cost(FakeDb(error), "groq", MODEL, 0.1, 0.0)

    assert "Cost ledger unavailable" in caplog.text


@pytest.mark.asyncio
async def test_unexpected_bugs_are_not_hidden() -> None:
    with pytest.raises(ValueError):
        await record_cost(FakeDb(ValueError("bug")), "groq", MODEL, 0.1, 0.0)


class FakePool:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.executed: list[str] = []
        self.closed = False

    async def execute(self, sql: str) -> None:
        if self.error:
            raise self.error
        self.executed.append(sql)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_connect_ledger_creates_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = FakePool()

    async def create_pool(dsn: str, **options: object) -> FakePool:
        return pool

    monkeypatch.setattr(asyncpg, "create_pool", create_pool)

    assert await connect_ledger("postgresql://fake") is pool
    assert pool.executed == [SCHEMA_SQL]


@pytest.mark.asyncio
async def test_unreachable_postgres_turns_the_ledger_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def create_pool(dsn: str, **options: object) -> None:
        raise OSError("connection refused")

    monkeypatch.setattr(asyncpg, "create_pool", create_pool)

    with caplog.at_level("WARNING"):
        assert await connect_ledger("postgresql://fake") is None

    assert "cost ledger disabled" in caplog.text


@pytest.mark.asyncio
async def test_failed_table_setup_closes_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = FakePool(error=asyncpg.PostgresError("no rights"))

    async def create_pool(dsn: str, **options: object) -> FakePool:
        return pool

    monkeypatch.setattr(asyncpg, "create_pool", create_pool)

    assert await connect_ledger("postgresql://fake") is None
    assert pool.closed  # no leaked connections


def test_table_has_every_column_the_insert_uses() -> None:
    for column in ("owner", "provider", "model", "cost_usd", "saved_usd"):
        assert column in SCHEMA_SQL and column in RECORD_SQL
