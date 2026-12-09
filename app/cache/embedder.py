import logging
from collections.abc import Callable

import numpy as np

logger = logging.getLogger(__name__)
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_embedder() -> Callable[[str], np.ndarray] | None:
    """Return a text-to-vector function, or None so the cache is switched off."""
    try:
        from fastembed import TextEmbedding  # imported here: a blocked DLL must not crash startup

        model = TextEmbedding(MODEL_NAME)
    except Exception:
        logger.warning("Embedding model unavailable, semantic cache disabled", exc_info=True)
        return None
    return lambda text: next(iter(model.embed([text])))
