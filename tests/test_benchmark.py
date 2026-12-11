import asyncio
from types import SimpleNamespace

import pytest

from scripts.benchmark import percentile, run


@pytest.mark.parametrize(("pct", "expected"), [(50, 50), (95, 95), (99, 99), (100, 100), (1, 1)])
def test_percentile_uses_nearest_rank(pct: float, expected: float) -> None:
    assert percentile(list(range(1, 101)), pct) == expected


def test_percentile_does_not_need_sorted_input() -> None:
    assert percentile([30.0, 10.0, 20.0], 50) == 20.0


def test_single_sample_is_every_percentile() -> None:
    assert percentile([7.0], 99) == 7.0


def test_empty_samples_are_rejected() -> None:
    with pytest.raises(IndexError):
        percentile([], 50)


class FakeGateway:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.in_flight = 0
        self.peak = 0

    async def post(self, url: str, json: dict[str, object]) -> SimpleNamespace:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return SimpleNamespace(status_code=self.status)


@pytest.mark.asyncio
async def test_run_records_one_timing_per_request() -> None:
    latencies, wall = await run(FakeGateway(), ["a", "b", "c", "d"], concurrency=2)

    assert len(latencies) == 4 and all(ms >= 5 for ms in latencies)
    assert wall > 0


@pytest.mark.asyncio
async def test_run_never_exceeds_the_concurrency_limit() -> None:
    gateway = FakeGateway()

    await run(gateway, [str(i) for i in range(12)], concurrency=3)

    assert gateway.peak == 3  # busy up to the limit, never beyond it


@pytest.mark.asyncio
async def test_run_refuses_to_report_numbers_for_failed_requests() -> None:
    with pytest.raises(RuntimeError, match="503"):
        await run(FakeGateway(status=503), ["a"], concurrency=1)
