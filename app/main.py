import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.batcher import Batcher, BatcherStopped, QueueFull, QueueTimeout
from app.cache import Cache
from app.models.base import Model, configure_torch_threads

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # whole multipart body for file models
MAX_TEXT_BODY_BYTES = 64 * 1024  # JSON body for text models; MAX_TEXT_CHARS needs at most ~12 KB even fully escaped
MAX_TEXT_CHARS = 2000


async def read_body(request: Request, limit: int) -> bytes:
    """Read the body, refusing with 413 past `limit`: up front from Content-Length when sent, and
    again on the bytes actually received, since Content-Length can lie or be absent (chunked)."""
    if int(request.headers.get("content-length") or 0) > limit:
        raise HTTPException(413, f"body larger than {limit} bytes")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise HTTPException(413, f"body larger than {limit} bytes")
    return bytes(body)


async def read_input(model: str, request: Request):
    """Pull the raw input out of the request. Async only to read the body."""
    m = request.app.state.models.get(model)
    if m is None:
        raise HTTPException(404, f"unknown model: {model}")
    if m.input_kind == "file":
        body = await read_body(request, MAX_UPLOAD_BYTES)

        async def replay():
            return {"type": "http.request", "body": body, "more_body": False}

        try:  # parse the already-capped bytes, not the stream
            form = await Request(request.scope, replay).form()
        except Exception:
            raise HTTPException(400, "expected multipart form with field 'file'") from None
        try:
            upload = form.get("file")
            if upload is None or isinstance(upload, str):
                raise HTTPException(400, "missing form field 'file'")
            return m, await upload.read()
        finally:
            await form.close()  # uploads over 1 MB spool to temp files; nobody else owns this form
    try:
        body = json.loads(await read_body(request, MAX_TEXT_BODY_BYTES))
    except (ValueError, RecursionError):  # RecursionError: deeply nested arrays fit easily in 64 KB
        raise HTTPException(400, "body must be JSON") from None
    if not isinstance(body, dict) or "text" not in body:
        raise HTTPException(400, "missing field 'text'")
    if isinstance(body["text"], str) and len(body["text"]) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"text longer than {MAX_TEXT_CHARS} characters")
    return m, body["text"]


def create_app(models: dict[str, Model] | None = None) -> FastAPI:
    mode = os.environ.get("FERRY_MODE", "batched")
    if mode not in ("naive", "batched"):
        raise ValueError(f"FERRY_MODE must be 'naive' or 'batched', got {mode!r}")
    backend = os.environ.get("FERRY_BACKEND", "torch")
    if backend not in ("torch", "onnx", "onnx-int8"):
        raise ValueError(f"FERRY_BACKEND must be 'torch', 'onnx' or 'onnx-int8', got {backend!r}")
    serial = os.environ.get("FERRY_SERIAL") == "1"
    max_batch_size = int(os.environ.get("FERRY_MAX_BATCH_SIZE", "8"))
    max_wait_ms = float(os.environ.get("FERRY_MAX_WAIT_MS", "5"))
    max_queue_size = int(os.environ.get("FERRY_MAX_QUEUE_SIZE", "64"))
    queue_timeout_ms = float(os.environ.get("FERRY_QUEUE_TIMEOUT_MS", "2000"))
    cache_on = os.environ.get("FERRY_CACHE") == "1"
    redis_url = os.environ.get("FERRY_REDIS_URL", "redis://127.0.0.1:6379/0")  # not localhost: on Windows it tries ::1 first and stalls ~2 s, past the 0.5 s timeout
    cache_ttl_s = int(os.environ.get("FERRY_CACHE_TTL_S", "3600"))
    lock = threading.Lock()
    threads = 0
    ort_threads = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal threads, ort_threads
        if models is None and backend == "torch":
            from app.models.distilbert import DistilBert
            from app.models.resnet import ResNet50

            app.state.models = {m.name: m for m in (ResNet50(), DistilBert())}
        elif models is None:
            from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx

            precision = "int8" if backend == "onnx-int8" else "fp32"
            app.state.models = {m.name: m for m in (ResNet50Onnx(precision), DistilBertOnnx(precision))}
        else:
            app.state.models = models
        for m in app.state.models.values():
            m.load()
        threads = configure_torch_threads()
        # ONNX models record their session's intra-op thread count; PyTorch models have none
        ort_threads = next((m.threads for m in app.state.models.values() if getattr(m, "threads", None)), None)
        app.state.batchers = {}
        if mode == "batched":
            # FERRY_MAX_QUEUE_SIZE_<MODEL> (e.g. _RESNET50) overrides the shared bound for one model: a slow
            # model needs a smaller queue to drain within the timeout (bound ~= throughput x timeout).
            app.state.batchers = {
                n: Batcher(m, max_batch_size, max_wait_ms,
                           int(os.environ.get(f"FERRY_MAX_QUEUE_SIZE_{n.upper()}", max_queue_size)), queue_timeout_ms)
                for n, m in app.state.models.items()}
            for b in app.state.batchers.values():
                b.start()
        app.state.cache = Cache(redis_url, cache_ttl_s) if cache_on else None
        if app.state.cache is not None:
            await app.state.cache.check()
        yield
        for b in app.state.batchers.values():
            await b.stop()
        if app.state.cache is not None:
            await app.state.cache.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        body = {"status": "ok", "models": list(request.app.state.models), "backend": backend, "torch_threads": threads,
                "ort_threads": ort_threads, "serial": serial, "mode": mode, "cache": cache_on,
                "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY")}
        if mode == "batched":
            body |= {"max_batch_size": max_batch_size, "max_wait_ms": max_wait_ms,
                     "max_queue_size": max_queue_size, "queue_timeout_ms": queue_timeout_ms,
                     "max_queue_sizes": {n: b.max_queue_size for n, b in request.app.state.batchers.items()}}
        return body

    def respond(m, result, batch_size, start, cached):
        return {"model": m.name, "result": result, "batch_size": batch_size,
                "latency_ms": (time.perf_counter() - start) * 1000, "cached": cached}

    def overloaded():
        return HTTPException(429, "server is overloaded, retry later", {"Retry-After": "1"})

    async def infer_batched(m, raw):
        batcher = app.state.batchers[m.name]
        if batcher.full():  # shed before paying for decode/tokenize; submit below is still the real check
            raise overloaded()
        try:
            item = await asyncio.to_thread(m.preprocess, raw)  # decode/tokenize off the event loop
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        try:
            return await batcher.submit(item)
        except QueueFull:  # filled while we were preprocessing
            raise overloaded() from None
        except QueueTimeout:
            raise HTTPException(504, "request waited too long in the queue") from None
        except BatcherStopped:
            raise HTTPException(503, "server is shutting down") from None

    # Runs in Starlette's thread pool (what a plain-def endpoint used), so requests run in parallel,
    # each with its own model call. That parallel-unbatched behaviour is the Phase 1 baseline.
    def infer_naive_sync(m, raw):
        try:
            item = m.preprocess(raw)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if serial:
            with lock:
                return m.postprocess(m.predict([item]))[0], 1
        return m.postprocess(m.predict([item]))[0], 1

    async def infer_naive(m, raw):
        return await run_in_threadpool(infer_naive_sync, m, raw)

    infer = infer_batched if mode == "batched" else infer_naive

    @app.post("/predict/{model}")
    async def predict(model: str, inp=Depends(read_input)):
        m, raw = inp
        start = time.perf_counter()
        cache = app.state.cache
        if cache is not None:
            key = cache.key(m, raw)  # raw input, before preprocessing
            hit = await cache.get(key)
            if hit is not None:
                return respond(m, hit, 0, start, True)  # batch_size 0: no model call ran
        result, batch_size = await infer(m, raw)
        if cache is not None:
            await cache.set(key, result)
        return respond(m, result, batch_size, start, False)

    return app


app = create_app()
