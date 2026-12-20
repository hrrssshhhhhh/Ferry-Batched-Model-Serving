import asyncio
import os
import threading
import time

import httpx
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
    assert body["ort_threads"] is None  # PyTorch-style models: no ONNX Runtime session
    assert body["serial"] is False
    assert body["omp_wait_policy"] == os.environ["OMP_WAIT_POLICY"]  # PASSIVE unless preset; see test_models.py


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


def test_unknown_backend_fails_at_startup(monkeypatch):
    monkeypatch.setenv("FERRY_BACKEND", "tensorrt")
    with pytest.raises(ValueError, match="FERRY_BACKEND"):
        create_app({"dummy": DummyModel()})


def test_health_reports_cache_off():
    with client() as c:
        assert c.get("/health").json()["cache"] is False


def _concurrent(c, n, **kwargs):
    out = [None] * n

    def hit(i):
        out[i] = c.post("/predict/dummy", json={"text": i}, **kwargs)

    ts = [threading.Thread(target=hit, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


def test_full_queue_is_429_with_retry_after(monkeypatch):
    monkeypatch.setenv("FERRY_MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("FERRY_MAX_QUEUE_SIZE", "1")
    monkeypatch.setenv("FERRY_QUEUE_TIMEOUT_MS", "10000")
    c, _ = batched(monkeypatch, delay=0.2, wait_ms="0")
    with c:
        rs = _concurrent(c, 8)
    codes = [r.status_code for r in rs]
    assert set(codes) == {200, 429} and codes.count(200) >= 2
    assert all(r.headers["retry-after"] == "1" for r in rs if r.status_code == 429)


def test_full_queue_sheds_before_preprocessing(monkeypatch):
    monkeypatch.setenv("FERRY_MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("FERRY_MAX_QUEUE_SIZE", "1")
    monkeypatch.setenv("FERRY_QUEUE_TIMEOUT_MS", "10000")
    c, models = batched(monkeypatch, delay=0.6, wait_ms="0")
    m, calls = models["dummy"], []
    orig = m.preprocess
    m.preprocess = lambda raw: calls.append(raw) or orig(raw)
    with c:
        ts = [threading.Thread(target=c.post, args=("/predict/dummy",), kwargs={"json": {"text": i}}) for i in (1, 2, 3)]
        for t in ts:  # 1 runs, 2 is collected for the next batch, 3 fills the 1-slot queue
            t.start()
            time.sleep(0.1)
        r = c.post("/predict/dummy", json={"text": 4})
        [t.join() for t in ts]
    assert r.status_code == 429 and r.headers["retry-after"] == "1"
    assert calls == [1, 2, 3]  # 4 was refused without being preprocessed


def test_per_model_queue_size_override(monkeypatch):
    monkeypatch.setenv("FERRY_MAX_QUEUE_SIZE_DUMMY", "3")
    c, _ = batched(monkeypatch)
    with c:
        h = c.get("/health").json()
    assert h["max_queue_size"] == 64 and h["max_queue_sizes"] == {"dummy": 3, "dummyfile": 64}


def test_request_stuck_in_queue_is_504(monkeypatch):
    monkeypatch.setenv("FERRY_MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("FERRY_QUEUE_TIMEOUT_MS", "100")
    c, models = batched(monkeypatch, delay=0.3, wait_ms="0")
    with c:
        rs = _concurrent(c, 4)
    codes = [r.status_code for r in rs]
    assert 200 in codes and 504 in codes and set(codes) <= {200, 504}
    assert len(models["dummy"].batches) == codes.count(200)  # timed-out requests never ran


def test_upload_over_5mb_is_413():
    with client() as c:
        assert c.post("/predict/dummyfile", files={"file": ("a", b"x" * (5 * 1024 * 1024))}).status_code == 413
        assert c.post("/predict/dummyfile", files={"file": ("a", b"x" * (4 * 1024 * 1024))}).status_code == 200


def test_text_limit_is_2000_chars():
    with client() as c:
        assert c.post("/predict/dummy", json={"text": "a" * 2001}).status_code == 413
        r = c.post("/predict/dummy", json={"text": "a" * 2000})
    assert r.status_code == 400  # passed the limit; the dummy model then rejects non-numbers


def test_body_limit_enforced_without_content_length():
    body = b'{"text": "' + b"a" * 100_000 + b'"}'
    with client() as c:  # a generator body is sent chunked, with no Content-Length header
        r = c.post("/predict/dummy", content=iter([body[i:i + 4096] for i in range(0, len(body), 4096)]),
                   headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_shutdown_finishes_inflight_and_fails_queued(monkeypatch):
    # Drives the lifespan by hand: TestClient tears down its event loop on exit, killing open requests.
    monkeypatch.setenv("FERRY_MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.setenv("FERRY_MAX_WAIT_MS", "0")
    app = create_app({"dummy": DummyModel(delay=0.5)})

    async def main():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as ac:
            async with app.router.lifespan_context(app):
                inflight = asyncio.create_task(ac.post("/predict/dummy", json={"text": 1}))
                await asyncio.sleep(0.15)  # its batch is executing
                queued = asyncio.create_task(ac.post("/predict/dummy", json={"text": 2}))
                await asyncio.sleep(0.1)
            # lifespan shutdown has run with both requests still open
            return await inflight, await queued

    inflight, queued = asyncio.run(main())
    assert inflight.status_code == 200 and inflight.json()["result"] == {"value": 2}
    assert queued.status_code == 503


def test_deeply_nested_json_is_400_not_500():
    with client() as c:
        r = c.post("/predict/dummy", content=b"[" * 30_000, headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_batch_workers_split_torch_threads(monkeypatch):
    import torch

    class ThreadCount(DummyModel):
        def predict(self, batch):
            self.seen = torch.get_num_threads()
            return super().predict(batch)

    before = torch.get_num_threads()
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.setenv("FERRY_TORCH_THREADS", "4")
    monkeypatch.setenv("FERRY_BATCH_WORKERS", "2")
    m = ThreadCount()
    try:
        with TestClient(create_app({"dummy": m})) as c:
            h = c.get("/health").json()
            assert c.post("/predict/dummy", json={"text": 1}).status_code == 200
    finally:
        torch.set_num_threads(before)
    assert h["batch_workers"] == 2 and h["torch_threads"] == 4
    assert m.seen == 2  # each worker thread runs on 4 // 2


@pytest.mark.parametrize("backend", ["onnx", "onnx-int8"])
def test_onnx_with_several_batch_workers_fails_at_startup(monkeypatch, backend):
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.setenv("FERRY_BACKEND", backend)
    monkeypatch.setenv("FERRY_BATCH_WORKERS", "2")
    with pytest.raises(ValueError, match="FERRY_BATCH_WORKERS"):
        create_app({"dummy": DummyModel()})


def test_batch_workers_check_skipped_in_naive_mode(monkeypatch):
    monkeypatch.setenv("FERRY_MODE", "naive")
    monkeypatch.setenv("FERRY_BACKEND", "onnx")
    monkeypatch.setenv("FERRY_BATCH_WORKERS", "2")
    create_app({"dummy": DummyModel()})  # naive mode never starts batch workers
