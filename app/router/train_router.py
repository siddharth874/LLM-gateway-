import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline

HERE = Path(__file__).parent
DATA_PATH = HERE / "training_data.jsonl"
MODEL_PATH = HERE / "router_model.joblib"


def load_examples(path: Path = DATA_PATH) -> tuple[list[str], list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [row["prompt"] for row in rows], [row["label"] for row in rows]


def build_model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )


def main() -> None:
    prompts, labels = load_examples()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_model(), prompts, labels, cv=folds)
    print(f"cross-validated accuracy: {scores.mean():.2f} (+/- {scores.std():.2f})")

    joblib.dump(build_model().fit(prompts, labels), MODEL_PATH)
    print(f"saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
