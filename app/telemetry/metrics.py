from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

# Our own registry: no Python-internals noise, and tests can't clash with a global one.
REGISTRY = CollectorRegistry()

# Labels only ever take a few fixed values. Never label by user or prompt: every new
# value creates a new time series in Prometheus and memory grows without bound.
REQUESTS = Counter(
    "gateway_requests_total", "Chat requests", ["provider", "tier", "outcome"], registry=REGISTRY
)
CACHE_LOOKUPS = Counter(
    "gateway_cache_lookups_total", "Semantic cache lookups", ["result"], registry=REGISTRY
)
FALLBACKS = Counter(
    "gateway_fallbacks_total", "Provider attempts that failed (the next provider is then tried)", ["provider"],
    registry=REGISTRY,
)
TIME_TO_FIRST_TOKEN = Histogram(
    "gateway_time_to_first_token_seconds", "Wait until the first chunk arrives", ["provider"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10), registry=REGISTRY,
)
COST_SAVED_USD = Counter(
    "gateway_cost_saved_usd_total", "Estimated money saved by cache hits", registry=REGISTRY
)


def render() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
