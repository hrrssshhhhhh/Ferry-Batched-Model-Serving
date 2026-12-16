import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request

from app.models.base import Model, configure_torch_threads


async def read_input(model: str, request: Request):
    """Pull the raw input out of the request. Async only to read the body; the route stays a plain def."""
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
    serial = os.environ.get("FERRY_SERIAL") == "1"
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
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "models": list(request.app.state.models), "torch_threads": threads, "serial": serial}

    # Plain def: runs in the thread pool, so requests run in parallel, each with its own
    # model call. That parallel-unbatched behaviour is the Phase 1 baseline.
    @app.post("/predict/{model}")
    def predict(model: str, inp=Depends(read_input)):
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
        return {"model": m.name, "result": result, "latency_ms": (time.perf_counter() - start) * 1000}

    return app


app = create_app()
