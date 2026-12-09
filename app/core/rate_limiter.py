import logging
import uuid

import redis.asyncio as redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

# Runs inside Redis in one step, so two requests can never both take the last slot.
SLIDING_WINDOW = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now - ARGV[1])
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[2]) then
    return 0
end
redis.call('ZADD', KEYS[1], now, ARGV[3])
redis.call('PEXPIRE', KEYS[1], ARGV[1])
return 1
"""


async def allow_request(
    client: redis.Redis, owner: str, limit: int, window_ms: int = 60_000
) -> bool:
    try:
        allowed = await client.eval(
            SLIDING_WINDOW, 1, f"rl:rpm:{owner}", window_ms, limit, uuid.uuid4().hex
        )
    except (RedisError, OSError):
        logger.warning("Rate limiter unavailable, allowing the request")
        return True
    return bool(allowed)
