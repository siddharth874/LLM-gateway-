import pytest
from prometheus_client import REGISTRY as DEFAULT_REGISTRY

from app.telemetry import metrics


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
