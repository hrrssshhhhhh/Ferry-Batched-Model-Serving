import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.ratelimit import RateLimiter
from tests.dummy_model import DummyModel


@pytest.fixture(autouse=True)
def mode(monkeypatch):
    monkeypatch.setenv("FERRY_MODE", "naive")


def post(c, **headers):
    return c.post("/predict/dummy", json={"text": 1}, headers=headers)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("FERRY_RATE_LIMIT_PER_MIN", raising=False)
    with TestClient(create_app({"dummy": DummyModel()})) as c:
        assert all(post(c).status_code == 200 for _ in range(20))


def test_over_limit_is_429_with_retry_after_and_counted(monkeypatch):
    monkeypatch.setenv("FERRY_RATE_LIMIT_PER_MIN", "2")
    with TestClient(create_app({"dummy": DummyModel()})) as c:
        assert [post(c).status_code for _ in range(3)] == [200, 200, 429]
        r = post(c)
        assert r.headers["retry-after"] == "60"
        assert c.get("/health").status_code == 200  # only /predict is limited
        assert 'ferry_requests_total{model="dummy",status="429",version="1"} 2.0' in c.get("/metrics").text
        assert c.post("/predict/nope", json={"text": 1}).status_code == 404  # unknown model: no 429 series, no quota used


def test_forged_cf_header_is_ignored_without_trusted_proxy(monkeypatch):
    monkeypatch.setenv("FERRY_RATE_LIMIT_PER_MIN", "1")
    monkeypatch.delenv("FERRY_TRUSTED_PROXY", raising=False)
    with TestClient(create_app({"dummy": DummyModel()})) as c:
        assert post(c, **{"CF-Connecting-IP": "1.1.1.1"}).status_code == 200
        assert post(c, **{"CF-Connecting-IP": "2.2.2.2"}).status_code == 429


def test_trusted_proxy_peer_is_keyed_by_cf_header_others_are_not():
    rl = RateLimiter(1, "localhost")
    assert asyncio.run(rl.client_ip("127.0.0.1", "9.9.9.9")) == "9.9.9.9"
    assert asyncio.run(rl.client_ip("127.0.0.1", None)) == "127.0.0.1"
    assert asyncio.run(rl.client_ip("172.30.0.9", "9.9.9.9")) == "172.30.0.9"  # not the proxy: header ignored


def test_unresolvable_proxy_trusts_nobody():
    assert asyncio.run(RateLimiter(1, "no-such-host.invalid").client_ip("127.0.0.1", "9.9.9.9")) == "127.0.0.1"


def test_ipv6_clients_are_keyed_by_their_64():
    rl = RateLimiter(1)
    assert asyncio.run(rl.client_ip("2001:db8:1:2::a", None)) == asyncio.run(rl.client_ip("2001:db8:1:2:ffff::b", None)) == "2001:db8:1:2::/64"
    assert asyncio.run(rl.client_ip("2001:db8:1:3::a", None)) == "2001:db8:1:3::/64"


def test_window_rollover_drops_old_counts(monkeypatch):
    t = [600.0]
    monkeypatch.setattr("app.ratelimit.time.time", lambda: t[0])
    rl = RateLimiter(1)
    assert rl.allow("a") and not rl.allow("a") and rl.allow("b")
    t[0] += 60
    assert rl.allow("a") and rl._counts == {"a": 1}
