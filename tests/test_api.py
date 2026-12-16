import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.dummy_model import DummyFileModel, DummyModel


@pytest.fixture(autouse=True)
def naive_by_default(monkeypatch):
    """The older tests target the naive server; batched tests opt in with FERRY_MODE=batched."""
    monkeypatch.setenv("FERRY_MODE", "naive")
    monkeypatch.delenv("FERRY_SERIAL", raising=False)


def client(monkeypatch=None, serial=False, delay=0.0):
    if monkeypatch:
        monkeypatch.setenv("FERRY_SERIAL", "1" if serial else "0")
    return TestClient(create_app({"dummy": DummyModel(delay), "dummyfile": DummyFileModel()}))


def test_health():
    with client() as c:
        body = c.get("/health").json()
    assert body["status"] == "ok"
    assert body["models"] == ["dummy", "dummyfile"]
    assert body["torch_threads"] >= 1
    assert body["serial"] is False


def test_predict_text():
    with client() as c:
        r = c.post("/predict/dummy", json={"text": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "dummy" and body["result"] == {"value": 8}
    assert body["latency_ms"] >= 0


def test_predict_file():
    with client() as c:
        r = c.post("/predict/dummyfile", files={"file": ("a.bin", b"12345")})
    assert r.status_code == 200
    assert r.json()["result"] == {"value": 10}


def test_unknown_model():
    with client() as c:
        assert c.post("/predict/nope", json={"text": 1}).status_code == 404


@pytest.mark.parametrize(
    "path,kwargs",
    [
        ("dummy", {"json": {"text": "not a number"}}),  # preprocess ValueError
        ("dummy", {"json": {"other": 1}}),  # missing field
        ("dummy", {"content": b"{bad", "headers": {"content-type": "application/json"}}),
        ("dummyfile", {"files": {"wrong": ("a", b"x")}}),  # missing field
        ("dummyfile", {"json": {"text": "x"}}),  # wrong content type
        ("dummyfile", {"files": {"file": ("a", b"")}}),  # preprocess ValueError
    ],
)
def test_bad_input_is_400(path, kwargs):
    with client() as c:
        r = c.post(f"/predict/{path}", **kwargs)
    assert r.status_code == 400
    assert "detail" in r.json()


def _burst(c):
    start = time.perf_counter()
    ts = [threading.Thread(target=c.post, args=("/predict/dummy",), kwargs={"json": {"text": 1}}) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return time.perf_counter() - start


def test_serial_flag_serialises(monkeypatch):
    with client(monkeypatch, serial=True, delay=0.2) as c:
        assert c.get("/health").json()["serial"] is True
        assert _burst(c) >= 0.55


def test_parallel_by_default(monkeypatch):
    with client(monkeypatch, serial=False, delay=0.2) as c:
        assert _burst(c) < 0.5


def batched(monkeypatch, delay=0.0, wait_ms="50"):
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.setenv("FERRY_MAX_WAIT_MS", wait_ms)
    models = {"dummy": DummyModel(delay), "dummyfile": DummyFileModel()}
    return TestClient(create_app(models)), models


def test_batched_happy_path_both_input_kinds(monkeypatch):
    c, _ = batched(monkeypatch)
    with c:
        h = c.get("/health").json()
        t = c.post("/predict/dummy", json={"text": 4}).json()
        f = c.post("/predict/dummyfile", files={"file": ("a.bin", b"12345")}).json()
    assert h["mode"] == "batched" and h["max_batch_size"] == 8 and h["max_wait_ms"] == 50
    assert t["result"] == {"value": 8} and t["batch_size"] == 1
    assert f["result"] == {"value": 10} and f["batch_size"] == 1


def test_naive_reports_batch_size_one():
    with client() as c:
        assert c.post("/predict/dummy", json={"text": 1}).json()["batch_size"] == 1
        assert c.get("/health").json()["mode"] == "naive"


def test_batched_concurrent_requests_are_batched(monkeypatch):
    c, models = batched(monkeypatch, delay=0.05, wait_ms="200")
    results = {}
    with c:
        def hit(i):
            results[i] = c.post("/predict/dummy", json={"text": i}).json()

        ts = [threading.Thread(target=hit, args=(i,)) for i in range(10)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    assert all(results[i]["result"] == {"value": 2 * i} for i in range(10))  # each caller gets its own answer
    assert max(r["batch_size"] for r in results.values()) > 1
    assert max(models["dummy"].batches) <= 8


def test_batched_bad_input_is_400_and_skips_batcher(monkeypatch):
    c, models = batched(monkeypatch)
    with c:
        assert c.post("/predict/dummy", json={"text": "nope"}).status_code == 400
        assert c.post("/predict/dummy", json={"other": 1}).status_code == 400
        assert c.post("/predict/dummyfile", files={"file": ("a", b"")}).status_code == 400
        assert c.post("/predict/nope", json={"text": 1}).status_code == 404
    assert models["dummy"].batches == [] and models["dummyfile"].batches == []


def test_unknown_mode_fails_at_startup(monkeypatch):
    monkeypatch.setenv("FERRY_MODE", "turbo")
    with pytest.raises(ValueError, match="FERRY_MODE"):
        create_app({"dummy": DummyModel()})
