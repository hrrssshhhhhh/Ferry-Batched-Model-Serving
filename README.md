# Ferry: Batched Model Serving

A model-serving server built from scratch in Python. It takes requests from many users at once, groups them into batches with a hand-written dynamic batcher (size-or-timeout, modelled on Triton and Ray Serve), runs them through ResNet-50 and DistilBERT SST-2, and stays up under overload by returning 429 instead of queueing forever. Planned experiments measure what each design choice buys: batching vs no batching, best batch size, the latency cost of waiting, backpressure under 2× overload, and PyTorch vs ONNX Runtime vs INT8.

Status: Phase 2 done (dynamic batcher). Headline (repeated runs at 50 users): batching serves DistilBERT about 1.25x faster than a tuned unbatched server (140 vs 112 req/s); ResNet-50 on CPU is about 0.8x, i.e. slower, so no gain ([results](results/README.md)). Full plan: [docs/PLAN.md](docs/PLAN.md).

## Run locally

```bash
uv sync
uv run pytest
```

Start the server (loads both models at startup):

```bash
uv run uvicorn app.main:app --port 8000 --limit-concurrency 512 --timeout-graceful-shutdown 30
```

`--limit-concurrency 512` makes Uvicorn answer 503 once 512 connections are open, before our code runs (far above the 100 users the benchmarks use, so it only matters under abuse). On Ctrl+C / SIGTERM Uvicorn stops accepting, waits up to `--timeout-graceful-shutdown` seconds for open requests (queued ones included, since the batcher is still running), then shuts the batcher down: a batch already executing always finishes and returns 200; anything still queued at that point gets 503.

```bash
curl -F "file=@cat.jpg" localhost:8000/predict/resnet50
curl -H "Content-Type: application/json" -d '{"text": "I loved this movie"}' localhost:8000/predict/distilbert
curl localhost:8000/health
```

`FERRY_MODE=batched` (default) groups concurrent requests into one model call; `FERRY_MODE=naive` runs one call per request. Batched mode tunes with `FERRY_MAX_BATCH_SIZE` (default 8) and `FERRY_MAX_WAIT_MS` (default 5). Run batched with `FERRY_TORCH_THREADS` = server cores (one inference thread uses them all) and naive with `FERRY_TORCH_THREADS=1`.

Set `FERRY_SERIAL=1` (naive mode) to run one model call at a time, and `FERRY_TORCH_THREADS=N` to fix PyTorch's thread count.

Reliability settings (batched mode; each model has its own queue):

- `FERRY_MAX_QUEUE_SIZE` (default 64): requests allowed to wait per model. When full the server answers 429 with `Retry-After: 1` at once instead of queueing forever.
- `FERRY_QUEUE_TIMEOUT_MS` (default 2000): a request still waiting this long after it was queued gets 504 and never runs. Once its batch has started it always finishes.

Result cache (both modes, OFF by default; keep it off for benchmarks, since repeated load-test inputs would all be hits):

- `FERRY_CACHE=1` turns it on; `FERRY_REDIS_URL` (default `redis://localhost:6379/0`); `FERRY_CACHE_TTL_S` (default 3600).
- Key: sha256 of model name + model version + raw input, checked before preprocessing. Responses carry `"cached": true/false`; a hit reports `batch_size: 0`. If Redis is down the server logs a warning and serves uncached. `/health` shows `"cache"`.

Input limits: uploads (the whole multipart body) up to 5 MB, text up to 2,000 characters (JSON body up to 64 KB); both are checked against Content-Length and against the bytes actually received. Images over 50 megapixels are refused with 400.

Status codes from `/predict/{model}`:

| Code | Meaning |
|------|---------|
| 200 | Prediction (or cache hit) |
| 400 | Bad input: not JSON / multipart, missing field, undecodable or over-50-MP image, empty text |
| 404 | Unknown model |
| 413 | Upload over 5 MB or text over 2,000 characters |
| 429 | Queue full; retry after `Retry-After` seconds |
| 503 | Server shutting down, or Uvicorn's `--limit-concurrency` reached |
| 504 | Waited longer than `FERRY_QUEUE_TIMEOUT_MS` in the queue |

Overload load test: `ResnetOpenUser` / `DistilbertOpenUser` in `loadtest/locustfile.py` send one request per user every 5 s regardless of server speed (open loop; arrival rate = users / 5). 429s are reported under `"<path> [429]"` and are not failures, so Locust's failure count is every other non-2xx (5xx, and any 4xx) plus connection errors.
