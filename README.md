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
uv run uvicorn app.main:app --port 8000 --limit-concurrency 512 --timeout-graceful-shutdown 30 --timeout-keep-alive 30
```

`--timeout-keep-alive 30`: Uvicorn's default closes a connection idle for 5 s, so a client that reuses a connection after about 5 s (like the open-loop load test, one request per user every 5 s) races the close and sees connection resets.

`--limit-concurrency 512` makes Uvicorn answer 503 once 512 connections are open (idle keep-alive ones included) or 512 requests are running, before our code runs. That is far above the 100 users of the closed-loop benchmarks, but each Locust user holds its own connection, so open-loop runs with more than about 500 users need it raised (for example `--limit-concurrency 2048` for 1,000 users). On Ctrl+C / SIGTERM Uvicorn stops accepting, waits up to `--timeout-graceful-shutdown` seconds for open requests (queued ones included, since the batcher is still running), then shuts the batcher down: a batch already executing always finishes and returns 200; anything still queued at that point gets 503. With the 2 s queue timeout the queue is normally empty long before 30 s; if the 30 s do run out, Uvicorn cancels the still-open requests first, and those clients see a closed connection rather than a 503.

```bash
curl -F "file=@cat.jpg" localhost:8000/predict/resnet50
curl -H "Content-Type: application/json" -d '{"text": "I loved this movie"}' localhost:8000/predict/distilbert
curl localhost:8000/health
```

`FERRY_MODE=batched` (default) groups concurrent requests into one model call; `FERRY_MODE=naive` runs one call per request. Batched mode tunes with `FERRY_MAX_BATCH_SIZE` (default 8) and `FERRY_MAX_WAIT_MS` (default 5). Run batched with `FERRY_TORCH_THREADS` = server cores (one inference thread uses them all) and naive with `FERRY_TORCH_THREADS=1`. `FERRY_BATCH_WORKERS=N` (default 1, PyTorch backend only) lets up to N batches per model run at once, each inference thread using `FERRY_TORCH_THREADS // N` threads; `/health` shows it as `batch_workers`.

Set `FERRY_SERIAL=1` (naive mode) to run one model call at a time, and `FERRY_TORCH_THREADS=N` to fix PyTorch's thread count.

Backend (`FERRY_BACKEND`, default `torch`): `onnx` serves both models with ONNX Runtime fp32, `onnx-int8` with INT8 (ResNet-50 static, DistilBERT dynamic). `FERRY_TORCH_THREADS` also sets ONNX Runtime's `intra_op_num_threads`, so both backends use the same cores (`/health` shows it as `ort_threads`). Both thread pools run with spin-waiting off (ONNX Runtime `session.intra_op.allow_spinning=0`, PyTorch `OMP_WAIT_POLICY=PASSIVE` set in `app/__init__.py` unless already set): idle spinning threads starved the image-decode threads on the same cores (see docs/LEARNING.md). Each export has a `manifest.json` naming the weights it came from; the server refuses an export made from other weights than it loads now. The ONNX files are not in git; build them once (about 330 MB of downloads, ~1 GB on disk under `data/` and `models/`):

```bash
uv run python -m scripts.fetch_eval_data   # Imagenette val + 100 calibration images, SST-2 validation -> data/
uv run python -m scripts.export_onnx       # -> models/<name>/onnx-fp32|onnx-int8/model.onnx + manifest.json
uv run python -m scripts.check_accuracy    # -> results/accuracy.csv (batch 1 and 8)
```

Reliability settings (batched mode; each model has its own queue):

- `FERRY_MAX_QUEUE_SIZE` (default 64): requests allowed to wait per model. When full the server answers 429 with `Retry-After: 1` at once instead of queueing forever.
- `FERRY_MAX_QUEUE_SIZE_<MODEL>` (e.g. `FERRY_MAX_QUEUE_SIZE_RESNET50`, `FERRY_MAX_QUEUE_SIZE_DISTILBERT`; not set by default): overrides `FERRY_MAX_QUEUE_SIZE` for that model only. `/health` lists the bound each model uses under `max_queue_sizes`.
- `FERRY_QUEUE_TIMEOUT_MS` (default 2000): a request still waiting this long after it was queued gets 504 and never runs. Once its batch has started it always finishes.

The real bound per model is therefore 64 queued, plus up to `FERRY_MAX_BATCH_SIZE` already taken out of the queue into the batch being collected, plus the batch currently running. Naive mode has none of these limits (only `--limit-concurrency`).

Sizing the queue: a request admitted at the back waits for the running batch, the batch being collected and everything queued ahead of it. To have overload answered with 429 rather than 504, keep `queue size + 2 x FERRY_MAX_BATCH_SIZE <= model throughput (req/s) x queue timeout (s)`. On the benchmark laptop ResNet-50 serves about 20 req/s under overload, so 20 x 2 - 16 = 24 (`FERRY_MAX_QUEUE_SIZE_RESNET50=24`); the shared default of 64 gave about 23% 504s at 2x load. DistilBERT (about 84 req/s under overload) has room to spare at 64: 84 x 2 - 16 = 152. The default stays 64 because throughput depends on the machine. A full queue is refused before the input is decoded or tokenized, so a 429 costs little work.

Result cache (both modes, OFF by default; keep it off for benchmarks, since repeated load-test inputs would all be hits):

- `FERRY_CACHE=1` turns it on; `FERRY_REDIS_URL` (default `redis://127.0.0.1:6379/0`, not `localhost`: on Windows that tries IPv6 first and stalls about 2 s, longer than the 0.5 s Redis timeout, so every cache call fails open); `FERRY_CACHE_TTL_S` (default 3600).
- Key: sha256 of model name + model version + raw input, checked before preprocessing. Responses carry `"cached": true/false`; a hit reports `batch_size: 0`. If Redis is down the server logs a warning and serves uncached (and logs an error at startup if it cannot reach Redis, so a wrong URL is not silent); Redis calls time out after 0.5 s with no retries, and a miss makes two calls (get, then set), so an outage can add up to about 1 s per request. `/health` shows `"cache"`.

Input limits: uploads (the whole multipart body) up to 5 MiB, text up to 2,000 characters (JSON body up to 64 KiB); both are checked against Content-Length and against the bytes actually received. Pillow's `MAX_IMAGE_PIXELS` is set to 25 MP: images between 25 and 50 megapixels only log a `DecompressionBombWarning` and are processed; images over 50 megapixels are refused with 400.

Status codes from `/predict/{model}`:

| Code | Meaning |
|------|---------|
| 200 | Prediction (or cache hit) |
| 400 | Bad input: not JSON / multipart, missing field, undecodable or over-50-MP image, empty text |
| 404 | Unknown model |
| 413 | Upload over 5 MiB, JSON body over 64 KiB, or text over 2,000 characters |
| 429 | Queue full; retry after `Retry-After` seconds |
| 503 | Server shutting down, or Uvicorn's `--limit-concurrency` reached |
| 504 | Waited longer than `FERRY_QUEUE_TIMEOUT_MS` in the queue |

Model versions and live swap (admin API). A model's versions are `torch` (the built-in PyTorch weights) plus every folder `models/<name>/<version>/` with a `manifest.json` (`onnx-fp32`, `onnx-int8` from `scripts.export_onnx`). The server starts on the version `FERRY_BACKEND` names; `/health` shows the active one per model under `"versions"`, which is authoritative after a swap (`"backend"` stays the `FERRY_BACKEND` startup value), and every prediction carries the `"version"` string of the model that ran it (also part of the cache key).

- `FERRY_ADMIN_TOKEN` (not set by default; never commit a real value): secret for every `/admin/*` route, sent as `Authorization: Bearer <token>` (scheme case-insensitive). The token must be ASCII (`secrets.token_urlsafe` is). Unset, every `/admin/*` route answers 404 and is left out of `/docs` (admin disabled, logged at startup); a missing or wrong token gets 401. Swap state lives in the process: run a single Uvicorn worker, and pass the token at run time (never bake it into an image).
- `GET /admin/models`: per model, the active version and the available ones.
- `POST /admin/models/{name}/activate/{version}`: loads the version in a background thread while the old one keeps serving, then switches between batches (a running batch finishes on the old version; the old model is freed once nothing uses it). Answers 200 `{"model", "previous", "active"}` once switched (activating the active version is a no-op), 404 for an unknown model or version, 409 while another swap of that model is loading, 500 if loading fails (the old version stays active).

```bash
export FERRY_ADMIN_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
curl -H "Authorization: Bearer $FERRY_ADMIN_TOKEN" localhost:8000/admin/models
curl -X POST -H "Authorization: Bearer $FERRY_ADMIN_TOKEN" localhost:8000/admin/models/resnet50/activate/onnx-int8
```

Swap load test: `uv run python -m scripts.run_swap --control` first (same load, no swaps: `results/swap_control.csv`), then `uv run python -m scripts.run_swap`, which swaps ResNet-50 through torch, onnx-fp32 and onnx-int8 every 15 s during a 90 s, 30-user Locust run against the shipped queue limits (64, 2 s timeout) and writes `results/swap.csv`. Both must show 0 failed requests; each exits non-zero if any request failed, Locust made no requests, or a swap was not 200.

Overload load test: `ResnetOpenUser` / `DistilbertOpenUser` in `loadtest/locustfile.py` send one request per user every 5 s regardless of server speed (open loop; arrival rate = users / 5). Every non-200 answer is reported under its own name `"<path> [<status>]"` (`[0]` = connection error), so the plain `"<path>"` row holds only 200s. 429s are not failures, so Locust's failure count is every other non-200 plus connection errors.

## Run with Docker

```bash
cp .env.example .env          # then set GRAFANA_ADMIN_PASSWORD (required) and optionally FERRY_ADMIN_TOKEN
docker compose up -d --build
```

| Service | URL | Notes |
|---|---|---|
| API | http://localhost:8000 | one Uvicorn worker; `/metrics` for Prometheus |
| Prometheus | http://localhost:9090 | scrapes the API every 5 s |
| Grafana | http://localhost:3000 | login `admin` + your `GRAFANA_ADMIN_PASSWORD`; open the dashboard "Ferry" |

Redis has no host port, so it is reachable only from other containers on the Compose network. The final image is about 2.5 GB, but the first build downloads under 1 GB (CPU-only PyTorch wheels plus the model weights); the weights are baked into the image, so later starts download nothing. `./models` is mounted read-only: the ONNX versions (`onnx-fp32`, `onnx-int8`) only exist if you exported them there first (see above). `FERRY_ADMIN_TOKEN` is passed at run time from `.env`, never baked into the image. `docker compose down` stops everything (add `-v` to also delete the Prometheus and Grafana data).

Metrics at `GET /metrics` (`/predict` only; unknown model names and 4xx for unreadable bodies are not counted):

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `ferry_requests_total` | counter | `model`, `version`, `status` | Predict requests by HTTP status and the version that served them |
| `ferry_request_latency_seconds` | histogram | `model`, `version` | End-to-end request latency |
| `ferry_queue_length` | gauge | `model` | Requests waiting in the batcher queue |
| `ferry_batch_size` | histogram | `model` | Items per model call |
| `ferry_cache_requests_total` | counter | `model`, `result` | Cache lookups (hit / miss) |
