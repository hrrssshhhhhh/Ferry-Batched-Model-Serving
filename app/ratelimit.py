import asyncio
import ipaddress
import time


class RateLimiter:
    """Fixed one-minute window per client IP, in memory (one worker). `per_min` <= 0 is off.

    Behind the tunnel the api's peer is the path-filter container, so `client_ip` trusts CF-Connecting-IP
    only when the peer is the address `trusted_proxy` (a hostname) resolves to; a direct client cannot spoof it."""

    def __init__(self, per_min: int, trusted_proxy: str | None = None):
        self.per_min = per_min
        self.trusted_proxy = trusted_proxy
        self._window = 0
        self._counts: dict[str, int] = {}  # dropped whole when the minute rolls over, so it cannot grow without bound
        self._trusted: set[str] = set()
        self._resolved_at = float("-inf")

    async def _is_trusted(self, peer: str) -> bool:
        if peer not in self._trusted and time.monotonic() - self._resolved_at > 30:  # the proxy may start after the api
            self._resolved_at = time.monotonic()
            try:  # off the event loop: in Docker a missing name (public profile off) takes ~4 s to fail
                self._trusted = {a[4][0] for a in await asyncio.get_running_loop().getaddrinfo(self.trusted_proxy, None)}
            except OSError:
                self._trusted = set()
        return peer in self._trusted

    async def client_ip(self, peer: str, cf_ip: str | None) -> str:
        ip = cf_ip.strip() if cf_ip and self.trusted_proxy and await self._is_trusted(peer) else peer
        try:  # an IPv6 client owns a whole /64 and can pick any address in it, so the /64 is the client
            return str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ":" in ip else ip
        except ValueError:
            return ip

    def allow(self, ip: str) -> bool:
        window = int(time.time() // 60)
        if window != self._window:
            self._window, self._counts = window, {}
        self._counts[ip] = n = self._counts.get(ip, 0) + 1
        return n <= self.per_min
