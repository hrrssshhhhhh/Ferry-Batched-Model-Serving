import threading

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.batcher import Batcher
from app.main import create_app
from tests.dummy_model import DummyModel
from tests.test_cache import cached_client
from tests.test_swap import AUTH, build, client as swap_client, env  # noqa: F401  (env: autouse fixture of the swap setup)


@pytest.fixture(autouse=True)
def mode(monkeypatch):
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.delenv("FERRY_CACHE", raising=False)


def scrape(c):
    r = c.get("/metrics")
    assert r.headers["content-type"].startswith("text/plain")
    return {(s.name, tuple(sorted(s.labels.items()))): s.value for f in text_string_to_metric_families(r.text) for s in f.samples}


def dummy_client():
    return TestClient(create_app({"dummy": DummyModel()}))


def test_request_counts_by_status():
    with dummy_client() as c:
        c.post("/predict/dummy", json={"text": 1})
        c.post("/predict/dummy", json={"text": 2})
        assert c.post("/predict/dummy", json={"text": "x"}).status_code == 400
        assert c.post("/predict/nope", json={"text": 1}).status_code == 404
        s = scrape(c)
    def count(status):
        return s[("ferry_requests_total", (("model", "dummy"), ("status", status), ("version", "1")))]
    assert count("200") == 2 and count("400") == 1
    assert not any(k[0] == "ferry_requests_total" and ("model", "nope") in k[1] for k in s)
    assert s[("ferry_request_latency_seconds_count", (("model", "dummy"), ("version", "1")))] == 3
    assert ("ferry_queue_length", (("model", "dummy"),)) in s


def test_429_is_counted(monkeypatch):
    monkeypatch.setattr(Batcher, "full", lambda self: True)
    with dummy_client() as c:
        assert c.post("/predict/dummy", json={"text": 1}).status_code == 429
        s = scrape(c)
    assert s[("ferry_requests_total", (("model", "dummy"), ("status", "429"), ("version", "1")))] == 1


def test_batch_size_counts_batches_not_requests(monkeypatch):
    monkeypatch.setenv("FERRY_MAX_WAIT_MS", "100")
    model = DummyModel()
    with TestClient(create_app({"dummy": model})) as c:
        ts = [threading.Thread(target=c.post, args=("/predict/dummy",), kwargs={"json": {"text": i}}) for i in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        s = scrape(c)
    assert s[("ferry_batch_size_count", (("model", "dummy"),))] == len(model.batches) < 4
    assert s[("ferry_batch_size_sum", (("model", "dummy"),))] == 4


def test_naive_mode_has_no_batch_observations(monkeypatch):
    monkeypatch.setenv("FERRY_MODE", "naive")
    with dummy_client() as c:
        c.post("/predict/dummy", json={"text": 1})
        s = scrape(c)
    assert not any(k[0].startswith("ferry_batch_size") or k[0] == "ferry_queue_length" for k in s)


def test_cache_hit_and_miss_counters(monkeypatch):
    c, _ = cached_client(monkeypatch, "batched")
    with c:
        for _ in range(2):
            c.post("/predict/dummy", json={"text": 4})
        s = scrape(c)
    def result(r):
        return s[("ferry_cache_requests_total", (("model", "dummy"), ("result", r)))]
    assert result("miss") == 1 and result("hit") == 1
    assert s[("ferry_requests_total", (("model", "dummy"), ("status", "200"), ("version", "1")))] == 2


def test_version_label_follows_a_swap():
    c, _ = swap_client()
    with c:
        c.post("/predict/dummy", json={"text": 1})
        assert c.post("/admin/models/dummy/activate/v2", headers=AUTH).status_code == 200
        c.post("/predict/dummy", json={"text": 1})
        s = scrape(c)
    for v in ("dummy-torch", "dummy-v2"):
        assert s[("ferry_requests_total", (("model", "dummy"), ("status", "200"), ("version", v)))] == 1
