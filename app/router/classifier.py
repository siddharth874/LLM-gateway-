import logging
from pathlib import Path
from typing import Literal

import joblib

from app.router.train_router import MODEL_PATH

logger = logging.getLogger(__name__)
Complexity = Literal["simple", "complex"]


class ComplexityRouter:
    def __init__(self, model_path: Path = MODEL_PATH, min_confidence: float = 0.6) -> None:
        self._min_confidence = min_confidence
        try:
            self._model = joblib.load(model_path)
        except Exception:  # a damaged pickle can raise almost anything
            logger.warning(
                "Router model not loaded, every prompt will use the strong model", exc_info=True
            )
            self._model = None

    def classify(self, prompt: str) -> Complexity:
        if self._model is None:
            return "complex"
        probabilities = self._model.predict_proba([prompt])[0]
        simple = probabilities[list(self._model.classes_).index("simple")]
        # Unsure counts as complex: a wrong cheap answer costs more than extra spend.
        return "simple" if simple >= self._min_confidence else "complex"
