import pytest
from pydantic import SecretStr

from app.config import ProviderKey
from app.router.load_balancer import WeightedRoundRobin


def pick(weights: dict[str, int], times: int) -> list[str]:
    keys = [ProviderKey(key=SecretStr(name), weight=w) for name, w in weights.items()]
    balancer = WeightedRoundRobin(keys)
    return [balancer.next().key.get_secret_value() for _ in range(times)]


def test_picks_follow_the_weights_and_are_spread_out() -> None:
    assert pick({"A": 3, "B": 1}, 4) == ["A", "A", "B", "A"]


def test_long_run_keeps_the_exact_split() -> None:
    picks = pick({"A": 3, "B": 1}, 400)

    assert picks.count("A") == 300
    assert picks.count("B") == 100


def test_single_key_is_always_used() -> None:
    assert pick({"A": 5}, 3) == ["A", "A", "A"]


def test_empty_list_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one key"):
        WeightedRoundRobin([])
