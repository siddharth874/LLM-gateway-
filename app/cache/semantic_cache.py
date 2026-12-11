import asyncio
import logging
import uuid
from collections.abc import Callable

import numpy as np
import redis.asyncio as redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


class SemanticCache:
    # shortcut: lookups scan every stored vector, fine for a few thousand entries;
    # upgrade to a Redis vector index beyond that.
    def __init__(
        self,
        client: redis.Redis,
        embed: Callable[[str], np.ndarray],
        threshold: float = 0.92,
        max_entries: int = 500,
        ttl_s: int = 3600,
        prefix: str = "cache",
        max_embeddings: int = 2,
    ) -> None:
        self._client, self._embed = client, embed
        self._threshold, self._max_entries, self._ttl_s = threshold, max_entries, ttl_s
        self._prefix = prefix
        self._slots = asyncio.Semaphore(max_embeddings)

    async def _vector(self, text: str) -> np.ndarray:
        # Embedding is heavy CPU work, so it runs in a thread and never blocks the event loop.
        # A few at a time: many at once starve the loop, and Redis replies then miss their timeout.
        async with self._slots:
            raw = await asyncio.to_thread(self._embed, text)
        vector = np.asarray(raw, dtype=np.float32)
        return vector / np.linalg.norm(vector)

    async def put(self, prompt: str, answer: str) -> None:
        try:
            vector = await self._vector(prompt)
            key = f"{self._prefix}:entry:{uuid.uuid4().hex}"
            pipe = self._client.pipeline()
            pipe.hset(key, mapping={"vector": vector.tobytes(), "answer": answer})
            pipe.expire(key, self._ttl_s)
            pipe.lpush(f"{self._prefix}:ids", key)
            pipe.ltrim(f"{self._prefix}:ids", 0, self._max_entries - 1)
            await pipe.execute()
        except (RedisError, OSError):
            logger.warning("Semantic cache unavailable, answer not stored")

    async def get(self, prompt: str) -> str | None:
        try:
            query = await self._vector(prompt)
            keys = await self._client.lrange(f"{self._prefix}:ids", 0, -1)
            pipe = self._client.pipeline()
            for key in keys:
                pipe.hget(key, "vector")
            stored = await pipe.execute()

            best_key, best_score = None, self._threshold
            for key, raw in zip(keys, stored):
                if raw is None:  # entry expired but is still listed
                    continue
                score = float(np.frombuffer(raw, dtype=np.float32) @ query)
                if score >= best_score:
                    best_key, best_score = key, score
            if best_key is None:
                return None
            answer = await self._client.hget(best_key, "answer")
            return answer.decode() if answer else None
        except (RedisError, OSError):
            logger.warning("Semantic cache unavailable, treating as a miss")
            return None
