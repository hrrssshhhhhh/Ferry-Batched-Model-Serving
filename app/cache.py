import hashlib
import json
import logging

from redis.asyncio import from_url
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from app.models.base import Model

log = logging.getLogger(__name__)


class Cache:
    """Redis result cache. Any Redis error is logged and treated as a miss: the cache must never
    fail a request."""

    def __init__(self, url: str, ttl_s: int):
        # Short timeouts and no retries: in an outage each call loses ~0.5 s, so a miss (get + set) ~1 s.
        self.redis = from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5, retry=Retry(NoBackoff(), 0))
        self.ttl_s = ttl_s

    @staticmethod
    def key(m: Model, raw) -> str:
        # json.dumps for non-bytes keeps keys distinct across JSON types (the string "4" vs the number 4).
        data = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
        h = hashlib.sha256()
        for part in (m.name.encode(), m.version.encode(), data):
            h.update(len(part).to_bytes(8, "big") + part)  # length-prefixed so fields cannot run together
        return "ferry:" + h.hexdigest()

    async def check(self) -> None:
        """Startup check: fail-open hides an unreachable Redis as silent misses, so say it once, loudly."""
        try:
            await self.redis.ping()
        except Exception as e:
            log.error("cache ON but Redis is unreachable, every request will be a miss: %r", e)

    async def get(self, key: str) -> dict | None:
        try:
            value = await self.redis.get(key)
            return None if value is None else json.loads(value)
        except Exception as e:
            log.warning("cache get failed, treating as miss: %r", e)
            return None

    async def set(self, key: str, result: dict) -> None:
        try:
            await self.redis.set(key, json.dumps(result), ex=self.ttl_s)
        except Exception as e:
            log.warning("cache set failed, skipping: %r", e)

    async def close(self) -> None:
        await self.redis.aclose()
