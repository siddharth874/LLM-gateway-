import logging

import redis.asyncio as redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


class CircuitBreaker:
    """CLOSED -> OPEN after repeated failures -> HALF_OPEN after a cooldown."""

    def __init__(
        self, client: redis.Redis, threshold: int = 5, window_s: int = 60, cooldown_s: int = 30
    ) -> None:
        self._client = client
        self._threshold, self._window_s, self._cooldown_s = threshold, window_s, cooldown_s

    def _key(self, provider: str, name: str) -> str:
        return f"cb:{provider}:{name}"

    async def allow(self, provider: str) -> bool:
        try:
            if await self._client.exists(self._key(provider, "open")):
                return False
            if not await self._client.exists(self._key(provider, "tripped")):
                return True
            # HALF_OPEN: exactly one request may test the provider.
            probe = self._key(provider, "probe")
            return bool(await self._client.set(probe, 1, nx=True, ex=self._cooldown_s))
        except (RedisError, OSError):
            logger.warning("Circuit breaker unavailable, allowing the request")
            return True

    async def record_success(self, provider: str) -> None:
        names = ("fails", "open", "tripped", "probe")
        try:
            await self._client.delete(*(self._key(provider, n) for n in names))
        except (RedisError, OSError):
            logger.warning("Circuit breaker could not record a success")

    async def record_failure(self, provider: str) -> None:
        try:
            half_open = await self._client.exists(
                self._key(provider, "tripped")
            ) and not await self._client.exists(self._key(provider, "open"))
            fails_key = self._key(provider, "fails")
            fails = await self._client.incr(fails_key)
            if fails == 1:
                await self._client.expire(fails_key, self._window_s)
            if half_open or fails >= self._threshold:
                await self._client.set(self._key(provider, "open"), 1, ex=self._cooldown_s)
                await self._client.set(self._key(provider, "tripped"), 1, ex=3600)
                await self._client.delete(self._key(provider, "probe"))
        except (RedisError, OSError):
            logger.warning("Circuit breaker could not record a failure")
