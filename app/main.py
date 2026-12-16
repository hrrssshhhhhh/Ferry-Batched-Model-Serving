import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request

from app.batcher import Batcher, BatcherStopped
from app.models.base import Model, configure_torch_threads


async def read_input(model: str, request: Request):
    """Pull the raw input out of the request. Async only to read the body."""
    m = request.app.state.models.get(model)
    if m is None:
        raise HTTPException(404, f"unknown model: {model}")
    if m.input_kind == "file":
        try:
            upload = (await request.form()).get("file")
        except Exception:
            raise HTTPException(400, "expected multipart form with field 'file'") from None
        if upload is None or isinstance(upload, str):
            raise HTTPException(400, "missing form field 'file'")
        return m, await upload.read()
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "body must be JSON") from None
    if not isinstance(body, dict) or "text" not in body:
        raise HTTPException(400, "missing field 'text'")
    return m, body["text"]


def create_app(models: dict[str, Model] | None = None) -> FastAPI:
    mode = os.environ.get("FERRY_MODE", "batched")
    if mode not in ("naive", "batched"):
        raise ValueError(f"FERRY_MODE must be 'naive' or 'batched', got {mode!r}")
    serial = os.environ.get("FERRY_SERIAL") == "1"
    max_batch_size = int(os.environ.get("FERRY_MAX_BATCH_SIZE", "8"))
    max_wait_ms = float(os.environ.get("FERRY_MAX_WAIT_MS", "5"))
    lock = threading.Lock()
    threads = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal threads
        if models is None:
            from app.models.distilbert import DistilBert
            from app.models.resnet import ResNet50

            app.state.models = {m.name: m for m in (ResNet50(), DistilBert())}
        else:
            app.state.models = models
        for m in app.state.models.values():
            m.load()
        threads = configure_torch_threads()
        app.state.batchers = {}
        if mode == "batched":
            app.state.batchers = {n: Batcher(m, max_batch_size, max_wait_ms) for n, m in app.state.models.items()}
            for b in app.state.batchers.values():
                b.start()
        yield
        for b in app.state.batchers.values():
            await b.stop()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        body = {"status": "ok", "models": list(request.app.state.models), "torch_threads": threads,
                "serial": serial, "mode": mode}
        if mode == "batched":
            body |= {"max_batch_size": max_batch_size, "max_wait_ms": max_wait_ms}
        return body

    def respond(m, result, batch_size, start):
        return {"model": m.name, "result": result, "batch_size": batch_size,
                "latency_ms": (time.perf_counter() - start) * 1000}

    async def predict_batched(model: str, inp=Depends(read_input)):
        m, raw = inp
        start = time.perf_counter()
        try:
            item = await asyncio.to_thread(m.preprocess, raw)  # decode/tokenize off the event loop
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        try:
            result, batch_size = await app.state.batchers[m.name].submit(item)
        except BatcherStopped:
            raise HTTPException(503, "server is shutting down") from None
        return respond(m, result, batch_size, start)

    # Plain def: runs in the thread pool, so requests run in parallel, each with its own
    # model call. That parallel-unbatched behaviour is the Phase 1 baseline.
    def predict_naive(model: str, inp=Depends(read_input)):
        m, raw = inp
        start = time.perf_counter()
        try:
            item = m.preprocess(raw)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if serial:
            with lock:
                result = m.postprocess(m.predict([item]))[0]
        else:
            result = m.postprocess(m.predict([item]))[0]
        return respond(m, result, 1, start)

    app.post("/predict/{model}")(predict_batched if mode == "batched" else predict_naive)
    return app


app = create_app()
