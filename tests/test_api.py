import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.dummy_model import DummyFileModel, DummyModel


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
