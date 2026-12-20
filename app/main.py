import asyncio
import functools
import hmac
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from app.batcher import Batcher, BatcherStopped, QueueFull, QueueTimeout
from app.cache import Cache
from app.metrics import make_metrics
from app.models import registry
from app.models.base import Model, configure_torch_threads, set_thread_torch_threads
from app.ratelimit import RateLimiter

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # whole multipart body for file models
MAX_TEXT_BODY_BYTES = 64 * 1024  # JSON body for text models; MAX_TEXT_CHARS needs at most ~12 KB even fully escaped
MAX_TEXT_CHARS = 2000
STARTUP_VERSIONS = {"torch": "torch", "onnx": "onnx-fp32", "onnx-int8": "onnx-int8"}  # FERRY_BACKEND -> registry version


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
    limiter = request.app.state.limiter
    if limiter.per_min > 0 and not limiter.allow(await limiter.client_ip(request.client.host, request.headers.get("cf-connecting-ip"))):
        request.app.state.metrics.requests.labels(m.name, m.version, "429").inc()  # counted here: predict() never runs
        raise HTTPException(429, "rate limit exceeded, retry later", {"Retry-After": "60"})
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


def create_app(models: dict[str, Model] | None = None, build=registry.build) -> FastAPI:
    """`models` replaces the real models (tests); `build(name, version)` makes the unloaded model a swap activates."""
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
    batch_workers = int(os.environ.get("FERRY_BATCH_WORKERS", "1"))  # batches that may execute at once, per model
    if batch_workers < 1:
        raise ValueError(f"FERRY_BATCH_WORKERS must be >= 1, got {batch_workers}")
    # an ONNX Runtime session has one intra-op pool, not one per thread; naive mode has no batch workers to check
    if batch_workers > 1 and backend != "torch" and mode == "batched":
        raise ValueError(f"FERRY_BATCH_WORKERS > 1 needs FERRY_BACKEND=torch, got {backend!r}")
    cache_on = os.environ.get("FERRY_CACHE") == "1"
    redis_url = os.environ.get("FERRY_REDIS_URL", "redis://127.0.0.1:6379/0")  # not localhost: on Windows it tries ::1 first and stalls ~2 s, past the 0.5 s timeout
    cache_ttl_s = int(os.environ.get("FERRY_CACHE_TTL_S", "3600"))
    admin_token = os.environ.get("FERRY_ADMIN_TOKEN") or None
    lock = threading.Lock()
    threads = 0
    # FERRY_RATE_LIMIT_PER_MIN: requests per client IP per minute on /predict; unset/0 = off.
    # FERRY_TRUSTED_PROXY: hostname of the container in front (the path filter); only its peers' CF-Connecting-IP is believed.
    rate_limit = int(os.environ.get("FERRY_RATE_LIMIT_PER_MIN") or 0)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal threads
        if admin_token is None:
            log.warning("FERRY_ADMIN_TOKEN not set: /admin/* is disabled (404)")
        start_version = STARTUP_VERSIONS[backend]
        app.state.models = models if models is not None else {n: build(n, start_version) for n in ("resnet50", "distilbert")}
        app.state.active = {n: start_version for n in app.state.models}  # registry version id per model
        for m in app.state.models.values():
            m.load()
        m = None  # this frame stays suspended until shutdown: keeping the startup model here would stop a swap freeing it
        threads = configure_torch_threads()
        app.state.batchers = {}
        if mode == "batched":
            # FERRY_MAX_QUEUE_SIZE_<MODEL> (e.g. _RESNET50) overrides the shared bound for one model: a slow
            # model needs a smaller queue to drain within the timeout (bound ~= throughput x timeout).
            # Each inference thread gets an equal share of the torch threads, so N batches at once use `threads` in all
            # (rounded down, at least 1: 10 threads and N=3 give 3 each, leaving one core unused).
            # Side effect for N > 1: torch keeps the last set_num_threads process-wide too, so any thread whose first torch op
            # comes after a worker started (preprocess and swap-load threads) runs at threads // N, not `threads`.
            init_worker = functools.partial(set_thread_torch_threads, max(1, threads // batch_workers))
            app.state.batchers = {
                n: Batcher(m, max_batch_size, max_wait_ms,
                           int(os.environ.get(f"FERRY_MAX_QUEUE_SIZE_{n.upper()}", max_queue_size)), queue_timeout_ms,
                           mx.batch_size.labels(n).observe, batch_workers, init_worker)
                for n, m in app.state.models.items()}
            for n, b in app.state.batchers.items():
                b.start()
                mx.queue_length.labels(n).set_function(b._queue.qsize)  # read at scrape time
        app.state.cache = Cache(redis_url, cache_ttl_s) if cache_on else None
        if app.state.cache is not None:
            await app.state.cache.check()
        yield
        for b in app.state.batchers.values():
            await b.stop()
        if app.state.cache is not None:
            await app.state.cache.close()

    app = FastAPI(lifespan=lifespan)
    mx = app.state.metrics = make_metrics()
    app.state.limiter = RateLimiter(rate_limit, os.environ.get("FERRY_TRUSTED_PROXY") or None)

    @app.get("/health")
    def health(request: Request):
        ms = request.app.state.models
        # ONNX models record their session's intra-op thread count; PyTorch models have none. Read live: a swap changes it.
        ort_threads = next((m.threads for m in ms.values() if getattr(m, "threads", None)), None)
        body = {"status": "ok", "models": list(ms), "backend": backend, "versions": dict(request.app.state.active),
                "torch_threads": threads, "ort_threads": ort_threads, "serial": serial, "mode": mode, "cache": cache_on,
                "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY")}
        if mode == "batched":
            body |= {"max_batch_size": max_batch_size, "max_wait_ms": max_wait_ms, "batch_workers": batch_workers,
                     "max_queue_size": max_queue_size, "queue_timeout_ms": queue_timeout_ms,
                     "max_queue_sizes": {n: b.max_queue_size for n, b in request.app.state.batchers.items()}}
        return body

    def respond(m, result, batch_size, start, cached):
        return {"model": m.name, "version": m.version, "result": result, "batch_size": batch_size,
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
                return m.postprocess(m.predict([item]))[0], 1, m
        return m.postprocess(m.predict([item]))[0], 1, m

    async def infer_naive(m, raw):
        return await run_in_threadpool(infer_naive_sync, m, raw)

    infer = infer_batched if mode == "batched" else infer_naive

    @app.post("/predict/{model}")
    async def predict(model: str, inp=Depends(read_input)):
        m, raw = inp
        start = time.perf_counter()
        cache = app.state.cache
        version, status = m.version, 500  # failures before a model ran are labelled with the version active on arrival
        try:
            if cache is not None:
                key = cache.key(m, raw)  # raw input, before preprocessing
                hit = await cache.get(key)
                mx.cache.labels(m.name, "hit" if hit is not None else "miss").inc()
                if hit is not None:
                    status = 200
                    return respond(m, hit, 0, start, True)  # batch_size 0: no model call ran
            # served: the model that ran it. In batched mode a swap while the request was queued makes it differ from m.
            result, batch_size, served = await infer(m, raw)
            version = served.version
            if cache is not None:
                await cache.set(key if served is m else cache.key(served, raw), result)
            status = 200
            return respond(served, result, batch_size, start, False)
        except HTTPException as e:
            status = e.status_code
            raise
        finally:
            mx.requests.labels(m.name, version, str(status)).inc()
            mx.latency.labels(m.name, version).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(mx.registry), media_type=CONTENT_TYPE_LATEST)

    def require_admin(authorization: str | None = Header(None)):
        if admin_token is None:
            raise HTTPException(404, "Not Found")  # admin disabled: look like the routes do not exist
        # Constant-time compare, so response timing does not reveal how much of a guessed token matched.
        scheme, _, cred = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(cred.strip().encode(), admin_token.encode()):
            raise HTTPException(401, "missing or wrong admin token", {"WWW-Authenticate": "Bearer"})

    # The dependency sits on the router, so every /admin route gets it, including ones added later.
    admin = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])
    loading: set[str] = set()  # models with a swap loading right now; one swap at a time per model

    @admin.get("/models")
    def list_models():
        return {n: {"active": app.state.active[n], "available": registry.versions(n)} for n in app.state.models}

    @admin.post("/models/{name}/activate/{version}")
    async def activate(name: str, version: str):
        """Load `version` in a worker thread while the old one keeps serving, then switch. Answers once switched."""
        if name not in app.state.models:
            raise HTTPException(404, f"unknown model: {name}")
        if version not in registry.versions(name):
            raise HTTPException(404, f"unknown version of {name}: {version}")
        if name in loading:
            raise HTTPException(409, f"a swap of {name} is already loading")
        previous = app.state.active[name]
        if version != previous:
            loading.add(name)
            load = None
            try:
                new = build(name, version)
                # Items already queued were preprocessed by the old object and will run on the new one.
                if type(new).preprocess is not type(app.state.models[name]).preprocess:
                    raise RuntimeError("versions of one model must share preprocess")
                load = asyncio.ensure_future(asyncio.to_thread(new.load))

                def load_ended(f):
                    # The guard lasts as long as the loading thread, not this request: a cancelled request must not
                    # let a second swap start while the first load still runs. Reading the outcome keeps a failed
                    # load after a cancelled request from being logged as "exception never retrieved".
                    loading.discard(name)
                    f.cancelled() or f.exception()

                load.add_done_callback(load_ended)
                await asyncio.shield(load)
            except Exception as e:
                raise HTTPException(500, f"loading {name} {version} failed, {previous} still active: {e}") from None
            finally:
                if load is None:  # failed before the load started
                    loading.discard(name)
            # No await from here to return: the switch is atomic on the event loop. The batcher reads its model once
            # per batch, so a running batch finishes on the old object; once that batch and the requests holding it
            # are done, nothing references the old model and it is freed.
            app.state.models[name] = new
            if name in app.state.batchers:
                app.state.batchers[name].model = new
            app.state.active[name] = version
        return {"model": name, "previous": previous, "active": version}

    app.include_router(admin, include_in_schema=admin_token is not None)  # disabled admin stays out of /docs too
    return app


app = create_app()
