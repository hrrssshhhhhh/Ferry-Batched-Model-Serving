# Ferry: Batched Model Serving

[![CI](https://github.com/hrrssshhhhhh/Ferry-Batched-Model-Serving/actions/workflows/ci.yml/badge.svg)](https://github.com/hrrssshhhhhh/Ferry-Batched-Model-Serving/actions/workflows/ci.yml)

A model-serving server built from scratch in Python. It takes requests from many users at once, groups them into batches with a hand-written dynamic batcher (size-or-timeout, modelled on Triton and Ray Serve), runs them through ResNet-50 and DistilBERT SST-2 on PyTorch or ONNX Runtime, and stays up under overload by answering 429 instead of queueing forever. Around that core: a Redis result cache, live model swaps between batches, Prometheus metrics with a Grafana dashboard, Docker Compose, CI, and a public demo through a Cloudflare tunnel with a path filter and a per-IP rate limit. Five experiments measure what each design choice buys on a laptop CPU, including where it bought nothing.

Status (Dec 20, 2026): complete. Phases 0-6 are merged; five experiments with 3 repeats each. Full numbers: [results/README.md](results/README.md). Plan: [docs/PLAN.md](docs/PLAN.md). Study notes: [docs/LEARNING.md](docs/LEARNING.md).

At a glance (one laptop CPU, medians of 3 runs):
- Batching with parallel batch workers raised DistilBERT peak throughput from 125 to 197 req/s; for ResNet-50, batching did not beat unbatched requests (28.9 vs 36.4 req/s).
- Static INT8 cut ResNet-50 p95 latency 82% for 0.36 top-1 points on ImageNet-V2 (10,000 images, all 1,000 classes: 69.53% vs 69.89%).
- At 2x overload, bounded queues kept DistilBERT p99 under 1 s (vs 11-12 s unbounded) at no throughput loss, in 12 of 12 runs without a crash. Getting a fair overload test took fixing two bugs in how the load generator paced requests.

![Grafana dashboard under load with a live model swap](docs/demo.gif)

*Grafana, requests/s by served version, during a 30-user Locust run (DistilBERT + ResNet-50). ResNet-50 is swapped live torch -> onnx-int8 -> torch: blue is onnx-int8 taking over, yellow is torch. 15,161 requests, 0 failures.*

## Architecture

```mermaid
flowchart TD
    C["Clients, Locust load tests"]
    subgraph PUB["Public demo only (compose profile public)"]
        CF["Cloudflare quick tunnel (cloudflared)"]
        F["Path filter (Caddy): only /health and /predict/*"]
    end
    A["API (FastAPI, one Uvicorn worker)<br/>per-IP rate limit, input checks,<br/>429 when the model's queue is full"]
    R[("Result cache (Redis)")]
    Q["Bounded queue per model<br/>(asyncio, 429 when full, 504 after timeout)"]
    B["Dynamic batcher<br/>sends a batch when it is full or max wait is up"]
    W["Inference threads (1 or more batch workers)<br/>ResNet-50, DistilBERT on PyTorch or ONNX Runtime"]
    REG["Model registry: models/name/version<br/>live swap via POST /admin/models/.../activate"]
    P["Prometheus + Grafana<br/>latency, queue, batch size, served version"]

    C -->|"HTTPS"| CF --> F --> A
    C -->|"local: port 8000"| A
    A <-->|"lookup / store"| R
    A -->|"decoded, tokenized item"| Q --> B --> W
    W -->|"results"| A
    REG -->|"load new version, switch between batches"| W
    P -.->|"scrapes /metrics"| A
```

Every request takes one path: API, the model's bounded queue, the batcher, an inference thread, and back. A repeated input is answered from Redis before it is queued. Prometheus scrapes `/metrics` from the API. The public demo adds the tunnel and the path filter in front; `/metrics`, `/admin/*` and `/docs` are not reachable through it.

## Results

Laptop CPU (Intel i5-13450HX, server on 10 logical cores, Locust on 2 others, on AC), 30 s warm-up, 60 s measured, a fresh server per run, medians of 3 runs, 50 closed-loop users unless stated. Details, min-max and caveats: [results/README.md](results/README.md), "Phase 6".

| # | Question | Result |
|---|---|---|
| 1 | How much does batching help? | DistilBERT: peak throughput 125.3 req/s unbatched -> 148.0 batched (1.18x) -> 197.9 with 5 parallel batch workers (1.58x). ResNet-50: no gain; unbatched peaked at 36.4 req/s, batched at 28.9. Batching did shorten the tail at 200 users (ResNet-50 p99 7.2 s vs 12 s unbatched). |
| 2 | Which batch size is best? | Batch 1 is clearly worst (27% / 42% below the best). Batch 4-8 best for ResNet-50 (28.4 / 28.1 req/s, p95 under 2,000 ms), 8-32 for DistilBERT (144-148 req/s, p95 at most 450 ms); differences above 4 are within run-to-run spread. |
| 3 | What does waiting cost? | Nothing measurable at 50 users: waiting 10 ms changed p95 by 0 ms and throughput by +0.3% / -0.2%, because batches fill before any wait timer runs out. |
| 4 | Does backpressure keep it alive? | Yes: at 2x load with limits on, 0 crashes, 0 5xx other than 504 and 0 connection errors in 12 runs; p99 of served requests 0.88-0.99 s (DistilBERT) and 2.3 s (ResNet-50) vs 11-12 s and 11 s with limits off, with no throughput lost (DistilBERT 118.93 vs 114.45 req/s served). ResNet-50 at the default queue of 64 got 12-16% 504s; the Phase 3 queue of 24 turns those into 429s. |
| 5 | Are ONNX and INT8 worth it? | Static INT8 cut ResNet-50 p95 by 82% (2,200 -> 390 ms, 5.6x req/s) with no measurable top-1 loss on Imagenette (87.44% vs 87.18%) and 0.36 points on ImageNet-V2, all 1,000 classes (69.53% vs 69.89%). Dynamic INT8 cut DistilBERT p95 by 55% (490 -> 220 ms, 2.1x req/s) for 0.8-0.9 accuracy points. Ratios are against Experiment 5's own PyTorch runs, about 10% slower than the same settings in Experiments 1-3; against those, INT8 is 5.0x / 1.8x. |

Also measured: five live model swaps under a 30-user load with 0 failed of 6,737 requests (Phase 4); a Redis cache at 25% repeated inputs gave about 1.2x throughput but no better p50 (Phase 3).

![Experiment 1: throughput vs users](results/plots/exp1_throughput_vs_users.png)

Experiment 1: on DistilBERT batching wins from 10 users up, and several smaller batches in parallel win more. On ResNet-50 batching did not beat ten single-thread requests side by side on this CPU (a likely reason, not tested: those already keep the cores busy).

![Experiment 2: batch size](results/plots/exp2_batch_size.png)

Experiment 2: batch size 1 is clearly worst; above 4 the differences are within run-to-run spread, so the default of 8 is a safe choice for both models.

![Experiment 3: max wait](results/plots/exp3_wait.png)

Experiment 3: at 50 users the wait timer made no measurable difference, because batches fill before it runs out (light load, where it could matter, was not tested).

![Experiment 4: backpressure at 2x load](results/plots/exp4_backpressure.png)

Experiment 4: with queue limits on, overload turns into fast 429s and served requests keep a p99 under 2.5 s; with limits off nothing is rejected but every request waits 10-12 s.

![Experiment 5: latency by backend](results/plots/exp5_backends.png)

Experiment 5: INT8 was the largest single speed-up in the project.

## Quick start (Docker)

```bash
cp .env.example .env          # then set GRAFANA_ADMIN_PASSWORD (required) and optionally FERRY_ADMIN_TOKEN
docker compose up -d --build
curl localhost:8000/health
```

| Service | URL | Notes |
|---|---|---|
| API | http://localhost:8000 | one Uvicorn worker; `/metrics` for Prometheus |
| Prometheus | http://localhost:9090 | scrapes the API every 5 s |
| Grafana | http://localhost:3000 | login `admin` + your `GRAFANA_ADMIN_PASSWORD`; open the dashboard "Ferry" |

Redis has no host port, so it is reachable only from other containers on the Compose network. The final image is about 2.5 GB, but the first build downloads under 1 GB (CPU-only PyTorch wheels plus the model weights); the weights are baked into the image, so later starts download nothing. `./models` is mounted read-only: the ONNX versions (`onnx-fp32`, `onnx-int8`) only exist if you exported them there first (see "Backends" below). `FERRY_ADMIN_TOKEN` is passed at run time from `.env`, never baked into the image. `docker compose down` stops everything (add `-v` to also delete the Prometheus and Grafana data).

Public demo through a Cloudflare quick tunnel: `docker compose --profile public up -d --build`; steps, smoke tests and limits in [docs/DEPLOY.md](docs/DEPLOY.md).

## Run locally

```bash
uv sync
uv run pytest
uv run uvicorn app.main:app --port 8000 --limit-concurrency 512 --timeout-graceful-shutdown 30 --timeout-keep-alive 30
```

```bash
curl -F "file=@cat.jpg" localhost:8000/predict/resnet50
curl -H "Content-Type: application/json" -d '{"text": "I loved this movie"}' localhost:8000/predict/distilbert
curl localhost:8000/health
```

## Reproduce the main result

Experiment 1 (batching on vs off, both models, 3 repeats; the published run took 4 h 23 min). Needs at least 12 logical cores (server on 0-9, Locust on 10-11), the laptop on AC and other apps closed; the harness refuses to overwrite a CSV, so move the published one aside first:

```bash
uv run python scripts/make_loadtest_data.py
mv results/exp1_batching.csv results/exp1_batching.published.csv
uv run python -m scripts.run_experiments exp1        # add --models distilbert for the headline only
uv run python scripts/plot_results.py
```

`uv run python -m scripts.run_experiments all --resume` runs all five experiments (the published run took about 7 h 20 min; the harness's own ETA is lower) and resumes after a crash.

## Design decisions

- **asyncio for I/O, one inference thread per batch worker.** The event loop only accepts requests and moves futures; decoding and tokenizing run in each request's own thread before queueing, and the model call runs off the loop, so a slow batch never blocks new requests or `/health`.
- **Size-or-timeout batching.** A batch leaves when it holds `max_batch_size` requests or `max_wait_ms` after its first request arrived. Busy: full batches at once. Quiet: a lone request waits at most a few ms.
- **Bounded queue + 429 instead of an unbounded queue.** An unbounded queue makes everyone slow under overload (12-17 s waits in Phase 3); a full queue answers 429 with `Retry-After` at once, before the input is decoded, and a 2 s queue timeout answers 504 so nothing waits forever.
- **Several batch workers (`FERRY_BATCH_WORKERS`).** On CPU, one batch on 10 threads scaled worse than 5 batches on 2 threads each for DistilBERT (1.34x, Experiment 1).
- **Swap models between batches.** A new version loads in the background; the reference switches between batches, so a batch never mixes versions and no request fails.
- **Rate limit in the app, path filter in Caddy.** Stock Caddy has no rate limiter; the app keys clients by Cloudflare's `CF-Connecting-IP`, trusted only from the filter container, and IPv6 clients by their /64.
- **Measure before claiming.** Pinned cores, an AC/idle-core preflight, 3 repeats with medians, a stall check, background CPU recorded per run, and negative results reported as they came.

## Limitations and next steps

- One laptop CPU, with 0.3-4.1 cores of background load during the benchmarks; absolute numbers will differ elsewhere. No GPU, where batching should matter much more.
- Batching did not beat the unbatched server for ResNet-50 on this CPU, and Experiment 3 at 50 users cannot show the cost of waiting (batches always filled); light-load runs were not done.
- The default queue of 64 is too deep for ResNet-50 on this CPU: at 2x load it got 12-16% 504s instead of 429s. `FERRY_MAX_QUEUE_SIZE_RESNET50=24` fixed that in Phase 3 (two runs, bursty load); not re-measured with spread-out arrivals.
- One Uvicorn worker: swap state, the rate limiter and the queues live in one process. Next: several workers sharing a Redis queue behind a load balancer, autoscaling on queue length.
- The public demo runs only while the laptop does, and the quick-tunnel URL changes per start.
- DistilBERT dynamic INT8 makes 17 of 872 answers depend on batch-mates (activation scales are computed per batch), and the cache keeps whichever answer came first. It is therefore not a default: the server starts on PyTorch fp32 unless `FERRY_BACKEND` says otherwise; use `onnx` (fp32) where answers must not depend on load. ResNet INT8 uses static scales (no batch effect); calibrated on 100 images from 10 Imagenette classes, it loses 0.36 top-1 points on ImageNet-V2 across all 1,000 classes; calibration on images from more classes was not tried.
- After a live swap the old model is freed when the last batch or request holding it finishes, on whatever thread drops that reference, possibly the event loop (a pause of a few milliseconds per swap; not measured).

## Credits

The batcher follows the ideas of NVIDIA Triton's dynamic batcher and Ray Serve's `@serve.batch` (size-or-timeout, max queue delay, bounded queue); no code was copied from either.

---

## Reference

### Server command

`--timeout-keep-alive 30`: Uvicorn's default closes a connection idle for 5 s, so a client that reuses a connection after about 5 s (like the open-loop load test, one request per user every 5 s) races the close and sees connection resets.

`--limit-concurrency 512` makes Uvicorn answer 503 once 512 connections are open (idle keep-alive ones included) or 512 requests are running, before our code runs. That is far above the 100 users of the closed-loop benchmarks, but each Locust user holds its own connection, so open-loop runs with more than about 500 users need it raised (for example `--limit-concurrency 2048` for 1,000 users). On Ctrl+C / SIGTERM Uvicorn stops accepting, waits up to `--timeout-graceful-shutdown` seconds for open requests (queued ones included, since the batcher is still running), then shuts the batcher down: a batch already executing always finishes and returns 200; anything still queued at that point gets 503. With the 2 s queue timeout the queue is normally empty long before 30 s; if the 30 s do run out, Uvicorn cancels the still-open requests first, and those clients see a closed connection rather than a 503.

### Modes and threads

`FERRY_MODE=batched` (default) groups concurrent requests into one model call; `FERRY_MODE=naive` runs one call per request. Batched mode tunes with `FERRY_MAX_BATCH_SIZE` (default 8) and `FERRY_MAX_WAIT_MS` (default 5). Run batched with `FERRY_TORCH_THREADS` = server cores (one inference thread uses them all) and naive with `FERRY_TORCH_THREADS=1`. `FERRY_BATCH_WORKERS=N` (default 1, PyTorch backend only) lets up to N batches per model run at once, each inference thread using `FERRY_TORCH_THREADS // N` threads (rounded down, at least 1, so pick N dividing the thread count); `/health` shows it as `batch_workers`.

Set `FERRY_SERIAL=1` (naive mode) to run one model call at a time, and `FERRY_TORCH_THREADS=N` to fix PyTorch's thread count.

### Backends

Backend (`FERRY_BACKEND`, default `torch`): `onnx` serves both models with ONNX Runtime fp32, `onnx-int8` with INT8 (ResNet-50 static, DistilBERT dynamic). `FERRY_TORCH_THREADS` also sets ONNX Runtime's `intra_op_num_threads`, so both backends use the same cores (`/health` shows it as `ort_threads`). Both thread pools run with spin-waiting off (ONNX Runtime `session.intra_op.allow_spinning=0`, PyTorch `OMP_WAIT_POLICY=PASSIVE` set in `app/__init__.py` unless already set): idle spinning threads starved the image-decode threads on the same cores (see docs/LEARNING.md). Each export has a `manifest.json` naming the weights it came from; the server refuses an export made from other weights than it loads now. The ONNX files are not in git; build them once (about 330 MB of downloads, ~1 GB on disk under `data/` and `models/`):

```bash
uv run python -m scripts.fetch_eval_data   # Imagenette val + 100 calibration images, SST-2 validation -> data/
uv run python -m scripts.export_onnx       # -> models/<name>/onnx-fp32|onnx-int8/model.onnx + manifest.json
uv run python -m scripts.check_accuracy    # -> results/accuracy.csv (batch 1 and 8)
# optional, 1.26 GB: ResNet-50 on ImageNet-V2, all 1,000 classes -> results/accuracy_imagenetv2.csv
uv run python -m scripts.fetch_eval_data --imagenetv2 && uv run python -m scripts.check_accuracy --imagenetv2
```

### Reliability settings

Batched mode; each model has its own queue:

- `FERRY_MAX_QUEUE_SIZE` (default 64): requests allowed to wait per model. When full the server answers 429 with `Retry-After: 1` at once instead of queueing forever.
- `FERRY_MAX_QUEUE_SIZE_<MODEL>` (e.g. `FERRY_MAX_QUEUE_SIZE_RESNET50`, `FERRY_MAX_QUEUE_SIZE_DISTILBERT`; not set by default): overrides `FERRY_MAX_QUEUE_SIZE` for that model only. `/health` lists the bound each model uses under `max_queue_sizes`.
- `FERRY_QUEUE_TIMEOUT_MS` (default 2000): a request still waiting this long after it was queued gets 504 and never runs. Once its batch has started it always finishes.

The real bound per model is therefore 64 queued, plus up to `FERRY_MAX_BATCH_SIZE` already taken out of the queue into the batch being collected, plus the batch currently running. Naive mode has none of these limits (only `--limit-concurrency`).

Sizing the queue: a request admitted at the back waits for the running batch, the batch being collected and everything queued ahead of it. To have overload answered with 429 rather than 504, keep `queue size + 2 x FERRY_MAX_BATCH_SIZE <= model throughput (req/s) x queue timeout (s)`. On the benchmark laptop ResNet-50 serves about 20 req/s under overload, so 20 x 2 - 16 = 24 (`FERRY_MAX_QUEUE_SIZE_RESNET50=24`); the shared default of 64 gave about 23% 504s at 2x load. DistilBERT (about 84 req/s under overload) has room to spare at 64: 84 x 2 - 16 = 152. The default stays 64 because throughput depends on the machine. A full queue is refused before the input is decoded or tokenized, so a 429 costs little work. (Dec 20, 2026: the "under overload" throughputs above come from Phase 3 runs whose load arrived in bursts once per second; see the correction in results/README.md. With spread-out arrivals, Experiment 4 measured 25.3-28.4 req/s for ResNet-50 and 117.2-119.7 for DistilBERT with limits on, so with the medians (25.85, 118.93) the rule gives about 35 and 220 on this laptop; 24 stays a safe, slightly conservative ResNet-50 setting, and at the default of 64 ResNet-50 got 12-16% 504s.)

### Rate limit (public runs)

- `FERRY_RATE_LIMIT_PER_MIN` (empty or 0 = off, the default): requests per client IP per minute on `/predict`, fixed one-minute window, in memory. Over the limit: 429 with `Retry-After: 60`. Set it (for example 30) for any public run; benchmarks run with it off.
- `FERRY_TRUSTED_PROXY` (Compose sets `filter`): the only peer whose `CF-Connecting-IP` header is believed; any other client is keyed by its own address. IPv6 clients are keyed by their /64. See docs/DEPLOY.md.

### Result cache

Both modes, OFF by default; keep it off for benchmarks, since repeated load-test inputs would all be hits:

- `FERRY_CACHE=1` turns it on; `FERRY_REDIS_URL` (default `redis://127.0.0.1:6379/0`, not `localhost`: on Windows that tries IPv6 first and stalls about 2 s, longer than the 0.5 s Redis timeout, so every cache call fails open); `FERRY_CACHE_TTL_S` (default 3600).
- Key: sha256 of model name + model version + raw input, checked before preprocessing. Responses carry `"cached": true/false`; a hit reports `batch_size: 0`. If Redis is down the server logs a warning and serves uncached (and logs an error at startup if it cannot reach Redis, so a wrong URL is not silent); Redis calls time out after 0.5 s with no retries, and a miss makes two calls (get, then set), so an outage can add up to about 1 s per request. `/health` shows `"cache"`.

### Input limits and status codes

Uploads (the whole multipart body) up to 5 MiB, text up to 2,000 characters (JSON body up to 64 KiB); both are checked against Content-Length and against the bytes actually received. Pillow's `MAX_IMAGE_PIXELS` is set to 25 MP: images between 25 and 50 megapixels only log a `DecompressionBombWarning` and are processed; images over 50 megapixels are refused with 400.

| Code | Meaning |
|------|---------|
| 200 | Prediction (or cache hit) |
| 400 | Bad input: not JSON / multipart, missing field, undecodable or over-50-MP image, empty text |
| 404 | Unknown model |
| 413 | Upload over 5 MiB, JSON body over 64 KiB, or text over 2,000 characters |
| 429 | Queue full, or per-IP rate limit reached; retry after `Retry-After` seconds |
| 503 | Server shutting down, or Uvicorn's `--limit-concurrency` reached |
| 504 | Waited longer than `FERRY_QUEUE_TIMEOUT_MS` in the queue |

### Model versions and live swap (admin API)

A model's versions are `torch` (the built-in PyTorch weights) plus every folder `models/<name>/<version>/` with a `manifest.json` (`onnx-fp32`, `onnx-int8` from `scripts.export_onnx`). The server starts on the version `FERRY_BACKEND` names; `/health` shows the active one per model under `"versions"`, which is authoritative after a swap (`"backend"` stays the `FERRY_BACKEND` startup value), and every prediction carries the `"version"` string of the model that ran it (also part of the cache key).

- `FERRY_ADMIN_TOKEN` (not set by default; never commit a real value): secret for every `/admin/*` route, sent as `Authorization: Bearer <token>` (scheme case-insensitive). The token must be ASCII (`secrets.token_urlsafe` is). Unset, every `/admin/*` route answers 404 and is left out of `/docs` (admin disabled, logged at startup); a missing or wrong token gets 401. Swap state lives in the process: run a single Uvicorn worker, and pass the token at run time (never bake it into an image).
- `GET /admin/models`: per model, the active version and the available ones.
- `POST /admin/models/{name}/activate/{version}`: loads the version in a background thread while the old one keeps serving, then switches between batches (a running batch finishes on the old version; the old model is freed once nothing uses it). Answers 200 `{"model", "previous", "active"}` once switched (activating the active version is a no-op), 404 for an unknown model or version, 409 while another swap of that model is loading, 500 if loading fails (the old version stays active).

```bash
export FERRY_ADMIN_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
curl -H "Authorization: Bearer $FERRY_ADMIN_TOKEN" localhost:8000/admin/models
curl -X POST -H "Authorization: Bearer $FERRY_ADMIN_TOKEN" localhost:8000/admin/models/resnet50/activate/onnx-int8
```

### Load tests

Swap load test: `uv run python -m scripts.run_swap --control` first (same load, no swaps: `results/swap_control.csv`), then `uv run python -m scripts.run_swap`, which swaps ResNet-50 through torch, onnx-fp32 and onnx-int8 every 15 s during a 90 s, 30-user Locust run against the shipped queue limits (64, 2 s timeout) and writes `results/swap.csv`. Both must show 0 failed requests; each exits non-zero if any request failed, Locust made no requests, or a swap was not 200.

Overload load test: `ResnetOpenUser` / `DistilbertOpenUser` in `loadtest/locustfile.py` send one request per user every 5 s regardless of server speed (open loop; arrival rate = users / 5). Each user waits a random 0-5 s before its first request and then restarts Locust's pacing clock, so arrivals are spread over time instead of one burst per second (Locust starts each second's users together, and `constant_throughput` would otherwise pace from the user's creation time). Every non-200 answer is reported under its own name `"<path> [<status>]"` (`[0]` = connection error), so the plain `"<path>"` row holds only 200s. 429s are not failures, so Locust's failure count is every other non-200 plus connection errors.

### Metrics

At `GET /metrics` (`/predict` only; unknown model names and 4xx for unreadable bodies are not counted):

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `ferry_requests_total` | counter | `model`, `version`, `status` | Predict requests by HTTP status and the version that served them |
| `ferry_request_latency_seconds` | histogram | `model`, `version` | End-to-end request latency |
| `ferry_queue_length` | gauge | `model` | Requests waiting in the batcher queue |
| `ferry_batch_size` | histogram | `model` | Items per model call |
| `ferry_cache_requests_total` | counter | `model`, `result` | Cache lookups (hit / miss) |
