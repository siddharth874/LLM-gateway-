from app.config import ProviderKey


class WeightedRoundRobin:
    """Smooth weighted round-robin: heavy keys go first but are spread out."""

    def __init__(self, keys: list[ProviderKey]) -> None:
        if not keys:
            raise ValueError("at least one key is required")
        self._keys = keys
        self._scores = [0] * len(keys)
        self._total = sum(key.weight for key in keys)

    def next(self) -> ProviderKey:
        for i, key in enumerate(self._keys):
            self._scores[i] += key.weight
        best = max(range(len(self._keys)), key=self._scores.__getitem__)
        self._scores[best] -= self._total
        return self._keys[best]
