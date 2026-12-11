from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.router.classifier import ComplexityRouter
from app.router.train_router import build_model, load_examples
from scripts import evals


class FixedRouter:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def classify(self, prompt: str) -> str:
        return self.answer


def perfect_embedder() -> Callable[[str], np.ndarray]:
    """Paraphrases get the same vector, look-alikes get unrelated ones."""
    index: dict[str, int] = {}
    for first, second in evals.SAME:
        index[first] = index[second] = len(set(index.values()))
    for pair in evals.DIFFERENT:
        for text in pair:
            index.setdefault(text, len(set(index.values())))
    basis = np.eye(len(set(index.values())))
    return lambda text: basis[index[text]]


def test_eval_pairs_are_balanced() -> None:
    assert len(evals.SAME) == len(evals.DIFFERENT) == 12
    assert len(evals.HELD_OUT_SIMPLE) == len(evals.HELD_OUT_COMPLEX) == 10


def test_held_out_prompts_are_not_in_the_training_data() -> None:
    trained_on = {prompt.strip().lower() for prompt in load_examples()[0]}
    held_out = evals.HELD_OUT_SIMPLE + evals.HELD_OUT_COMPLEX

    assert not trained_on & {prompt.strip().lower() for prompt in held_out}
    assert len(set(held_out)) == len(held_out)


def test_perfect_embedder_finds_every_paraphrase_and_no_look_alike() -> None:
    report = evals.cache_report(perfect_embedder())

    assert all(result == (12, 0) for result in report.values())


def test_blind_embedder_cannot_tell_look_alikes_apart() -> None:
    report = evals.cache_report(lambda text: np.array([1.0, 0.0]))

    assert all(result == (12, 12) for result in report.values())  # everything "matches"


def test_router_report_counts_the_costly_mistake() -> None:
    always_cheap = evals.router_report(FixedRouter("simple"))
    always_strong = evals.router_report(FixedRouter("complex"))

    assert always_cheap == {"simple_to_cheap": 10, "complex_to_strong": 0, "complex_to_cheap": 10}
    assert always_strong == {"simple_to_cheap": 0, "complex_to_strong": 10, "complex_to_cheap": 0}


def test_trained_router_rarely_sends_hard_prompts_to_the_cheap_model(tmp_path: Path) -> None:
    prompts, labels = load_examples()
    path = tmp_path / "router_model.joblib"
    joblib.dump(build_model().fit(prompts, labels), path)

    report = evals.router_report(ComplexityRouter(path))

    assert report["complex_to_cheap"] <= 1  # measured 0 of 10; one slip is the most we accept
    assert report["simple_to_cheap"] >= 5  # measured 6 of 10: it plays safe on easy prompts


@pytest.mark.parametrize("bar", evals.BARS)
def test_every_bar_is_a_sensible_similarity(bar: float) -> None:
    assert 0.5 < bar < 1.0
