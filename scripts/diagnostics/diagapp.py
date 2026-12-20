"""Ferry app plus instrumentation for the limits-on shedding question (diagnostic only, not used by the server).
Records every /predict arrival (server-side, after HTTP parsing) with its status, and samples every ~5 ms:
event-loop lag, DistilBERT queue length, batches in flight. GET /diag_dump?path=... writes JSON."""
import asyncio
import json
import time

from fastapi import Query

from app.main import app

arrivals: list = []  # (t_arrive, t_done, status)
samples: list = []   # (t, loop_lag_s, qsize, inflight)
_started = False


async def _sampler():
    b = app.state.batchers["distilbert"]
    while True:
        t0 = time.perf_counter()
        await asyncio.sleep(0.005)
        t1 = time.perf_counter()
        samples.append((t1, t1 - t0 - 0.005, b._queue.qsize(), len(b._inflight)))


@app.middleware("http")
async def _record(request, call_next):
    global _started
    if not _started:
        _started = True
        asyncio.get_running_loop().create_task(_sampler())
    t = time.perf_counter()
    resp = await call_next(request)
    if request.url.path.startswith("/predict"):
        arrivals.append((t, time.perf_counter(), resp.status_code))
    return resp


@app.get("/diag_dump")
def _dump(path: str = Query(...)):
    with open(path, "w") as f:
        json.dump({"arrivals": arrivals, "samples": samples}, f)
    return {"arrivals": len(arrivals), "samples": len(samples)}
