from pathlib import Path

import joblib
import pytest
from sklearn.model_selection import StratifiedKFold, cross_val_score

from app.router.classifier import ComplexityRouter
from app.router.train_router import build_model, load_examples

EASY = "What is the capital of Italy?"
HARD = "Design a sharded database for a global payments system and explain failure handling."


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    prompts, labels = load_examples()
    path = tmp_path / "router_model.joblib"
    joblib.dump(build_model().fit(prompts, labels), path)
    return path


def test_training_data_is_valid_and_balanced() -> None:
    prompts, labels = load_examples()

    assert sorted(set(labels)) == ["complex", "simple"]
    assert labels.count("simple") == labels.count("complex")
    assert all(prompt.strip() for prompt in prompts)


def test_model_quality_stays_above_the_bar() -> None:
    prompts, labels = load_examples()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    assert cross_val_score(build_model(), prompts, labels, cv=folds).mean() >= 0.8


def test_obvious_prompts_are_sorted_correctly(model_path: Path) -> None:
    router = ComplexityRouter(model_path)

    assert router.classify(EASY) == "simple"
    assert router.classify(HARD) == "complex"


def test_confidence_bar_controls_the_cheap_route(model_path: Path) -> None:
    assert ComplexityRouter(model_path, min_confidence=0.99).classify(EASY) == "complex"
    assert ComplexityRouter(model_path, min_confidence=0.0).classify(HARD) == "simple"


def test_missing_model_falls_back_to_the_strong_model(tmp_path: Path) -> None:
    router = ComplexityRouter(tmp_path / "does_not_exist.joblib")

    assert router.classify(EASY) == "complex"


def test_damaged_model_file_falls_back_to_the_strong_model(tmp_path: Path) -> None:
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"this is not a model")

    assert ComplexityRouter(broken).classify(EASY) == "complex"
