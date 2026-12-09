import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.cache.embedder import MODEL_NAME, load_embedder


class FakeTextEmbedding:
    def __init__(self, name: str) -> None:
        self.name = name

    def embed(self, texts: list[str]):
        return iter([np.array([float(len(text)), 1.0]) for text in texts])


def test_embedder_turns_text_into_a_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=FakeTextEmbedding))

    embed = load_embedder()

    assert embed is not None
    assert embed("abc").tolist() == [3.0, 1.0]


def test_embedder_loads_the_approved_model(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []

    class Spy(FakeTextEmbedding):
        def __init__(self, name: str) -> None:
            loaded.append(name)
            super().__init__(name)

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=Spy))

    load_embedder()

    assert loaded == [MODEL_NAME] == ["BAAI/bge-small-en-v1.5"]


def test_blocked_library_switches_the_cache_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes `import fastembed` fail

    assert load_embedder() is None


def test_failed_model_download_switches_the_cache_off(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_internet(name: str) -> None:
        raise OSError("download failed")

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=no_internet))

    assert load_embedder() is None
