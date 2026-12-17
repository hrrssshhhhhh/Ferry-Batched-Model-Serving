import logging

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.cache import Cache
from app.main import create_app
from tests.dummy_model import DummyFileModel, DummyModel


def cached_client(monkeypatch, mode, server=None):
    monkeypatch.setenv("FERRY_MODE", mode)
    monkeypatch.setenv("FERRY_CACHE", "1")
    monkeypatch.setattr("app.cache.from_url", lambda url, **kw: fakeredis.FakeAsyncRedis(server=server))
    models = {"dummy": DummyModel(), "dummyfile": DummyFileModel()}
    return TestClient(create_app(models)), models


@pytest.mark.parametrize("mode", ["naive", "batched"])
def test_second_identical_request_is_a_cache_hit(monkeypatch, mode):
    c, models = cached_client(monkeypatch, mode)
    with c:
        assert c.get("/health").json()["cache"] is True
        first = c.post("/predict/dummy", json={"text": 4}).json()
        second = c.post("/predict/dummy", json={"text": 4}).json()
        other = c.post("/predict/dummy", json={"text": 5}).json()
        f1 = c.post("/predict/dummyfile", files={"file": ("a", b"123")}).json()
        f2 = c.post("/predict/dummyfile", files={"file": ("b", b"123")}).json()
    assert first["cached"] is False and second["cached"] is True and other["cached"] is False
    assert second["result"] == first["result"] == {"value": 8} and second["batch_size"] == 0
    assert f1["cached"] is False and f2["cached"] is True and f2["result"] == {"value": 6}
    assert len(models["dummy"].batches) == 2 and len(models["dummyfile"].batches) == 1


def test_errors_are_not_cached(monkeypatch):
    c, _ = cached_client(monkeypatch, "batched")
    with c:
        assert c.post("/predict/dummy", json={"text": "x"}).status_code == 400
        assert c.post("/predict/dummy", json={"text": "x"}).status_code == 400


@pytest.mark.parametrize("mode", ["naive", "batched"])
def test_redis_outage_never_fails_a_request(monkeypatch, mode, caplog):
    server = fakeredis.FakeServer()
    server.connected = False  # every Redis call raises ConnectionError
    c, _ = cached_client(monkeypatch, mode, server)
    with caplog.at_level(logging.WARNING, logger="app.cache"), c:
        rs = [c.post("/predict/dummy", json={"text": 4}) for _ in range(2)]
    assert all(r.status_code == 200 and r.json()["cached"] is False for r in rs)
    assert "cache get failed" in caplog.text and "cache set failed" in caplog.text
    assert "Redis is unreachable" in caplog.text


def test_key_covers_name_version_and_input():
    a, b = DummyModel(), DummyModel()
    b.version = "2"
    assert Cache.key(a, 4) == Cache.key(DummyModel(), 4)
    assert len({Cache.key(a, 4), Cache.key(b, 4), Cache.key(a, 5), Cache.key(a, "4"), Cache.key(DummyFileModel(), 4)}) == 5
    assert Cache.key(DummyFileModel(), b"4") != Cache.key(DummyFileModel(), "4")


def test_corrupt_cache_value_is_a_miss(monkeypatch, caplog):
    server = fakeredis.FakeServer()
    c, models = cached_client(monkeypatch, "batched", server)
    fakeredis.FakeRedis(server=server).set(Cache.key(models["dummy"], 4), b"not json")
    with caplog.at_level(logging.WARNING, logger="app.cache"), c:
        r = c.post("/predict/dummy", json={"text": 4})
    assert r.status_code == 200 and r.json()["cached"] is False and r.json()["result"] == {"value": 8}
