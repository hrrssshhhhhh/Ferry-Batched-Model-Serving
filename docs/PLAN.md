# Ferry: end-to-end build plan

Dec 16, 2026 · Harsh Jogani

## Overview

Ferry is a model-serving server you build from scratch in Python: it takes requests from many users at once, groups them into batches, runs them through ML models and returns results fast without crashing. It is a backend and ML-infrastructure project, not a RAG or chatbot app. Plan length: 7 phases (plus a demo-page add-on) over about 7–8 weeks at 2–3 hours a day, including one buffer week for the heavy phases (4 and 6).

### What it proves to readers

- **Recruiters:** you can build fast, reliable backend systems (queues, concurrency, monitoring, Docker, cloud).
- **Admissions:** you combine ML with systems engineering, next to NeuroSeg (ML research) and Learning to Race (algorithms from scratch).
- **Interviewers:** you can answer "design a system to serve a model to many users" with numbers you measured yourself.

### Models it serves (public models keep the project separate from NeuroSeg)

| Model | Task | Input | Why |
|---|---|---|---|
| ResNet-50 (torchvision) | Image classification | Image | Standard vision benchmark everyone knows |
| DistilBERT SST-2 (Hugging Face) | Sentiment | Text | Shows the engine is not image-only |
| NeuroSeg ResUNet (optional) | CT segmentation | Image | One-line demo in the README only |

### Definition of done

- [x] One command (`docker compose up`) starts the server, Redis, Prometheus and Grafana
- [x] Dynamic batcher written by you, with max batch size and max wait time settings
- [x] Backpressure: server returns 429 when the queue is full and never crashes under 2× overload (Experiment 4: 12 runs at 2x, 0 crashes, 0 connection errors, no 5xx other than 504; ResNet-50 at the default queue of 64 got 12-16% 504s, which `FERRY_MAX_QUEUE_SIZE_RESNET50=24` turned into 429s in Phase 3)
- [x] Model versions swap live with zero failed requests
- [x] Five experiments run, each with a plot and a result line in the README
- [x] Live demo on a cloud machine and CI tests passing on GitHub (deviation: the demo runs from the laptop through a Cloudflare quick tunnel, not a cloud machine; see Phase 6)
- ~~Demo page on Vercel: a stranger can run a prediction and the 100-user burst from their phone~~ Dropped (Dec 20, 2026): see Phase 6b

## Tech stack

The server, scripts and tests are Python 3.12; the rest is YAML config files, a few Bash commands, and a small React (Vite) page for the live demo in Phase 6b (dropped Dec 20, 2026). Every tool is free and runs on a laptop CPU.

| Layer | Tool | What it does in Ferry | Phase |
|---|---|---|---|
| Language | Python 3.12 + uv | Code and fast package/env management | 0 |
| API | FastAPI + Uvicorn | HTTP endpoints: `/predict/{model}`, `/health`, `/metrics` | 1 |
| Concurrency | asyncio (built in) | Handles many requests at once; powers the batcher | 2 |
| Models | PyTorch, torchvision, Hugging Face Transformers | ResNet-50 and DistilBERT SST-2 | 1 |
| Speed-up | ONNX Runtime (+ Optimum for DistilBERT) | Faster CPU inference, INT8 quantization | 4 |
| Cache | Redis | Result cache (a shared queue for several workers is future work, not in this plan) | 3 |
| Load testing | Locust | Simulates hundreds of users, reports p50/p95/p99 and req/s | 1 |
| Metrics | prometheus_client | Counters, gauges, latency histograms at `/metrics` | 5 |
| Dashboard | Prometheus + Grafana | Collects metrics every few seconds and draws live charts | 5 |
| Packaging | Docker + Docker Compose | One command starts every service | 5 |
| Testing / CI | pytest + GitHub Actions | Tests run on every push | 1 onward |
| Cloud | Cloudflare quick tunnel from the laptop (free) | Public live demo | 6 |
| Demo page | React (Vite) on Vercel | Shows batching to non-technical visitors | 6b |

**Why build the batcher yourself instead of using Triton or Ray Serve:** those tools already do dynamic batching, so writing your own shows you understand how it works. Mention them in the README as the production tools you modelled the design on.

## Architecture and repo structure

Every request goes through one path: gateway, queue, batcher, model, and back to the caller. Redis, monitoring and the model registry sit beside that path.

Architecture diagram: see the README, section [Architecture](../README.md#architecture) (Mermaid, kept up to date there).

The batcher is the only box with real design trade-offs, so it gets the most code, tests and experiments.

### Repo layout

```
Ferry-Batched-Model-Serving/
├─ app/
│  ├─ main.py            # FastAPI app, routes, startup/shutdown
│  ├─ batcher.py         # dynamic batcher (the core)
│  ├─ queueing.py        # bounded queues, backpressure, timeouts
│  ├─ cache.py           # Redis result cache
│  ├─ metrics.py         # Prometheus counters and histograms
│  ├─ registry.py        # model versions and live swap
│  └─ models/
│     ├─ base.py         # Model interface: load, preprocess, predict, postprocess
│     ├─ resnet.py
│     └─ distilbert.py
├─ scripts/              # ONNX export, quantization, accuracy checks
├─ loadtest/locustfile.py
├─ tests/                # pytest unit and integration tests
├─ results/              # CSVs and plots from experiments
├─ deploy/               # prometheus.yml, grafana dashboard JSON
├─ web/                  # Vite demo page (Phase 6b, dropped)
├─ Dockerfile
├─ docker-compose.yml
├─ .github/workflows/ci.yml
└─ README.md
```

## Step-by-step build plan

Seven phases, each ending with something that works and a commit on GitHub. Do them in order: every phase builds on the last. Times assume 2–3 hours a day.

### Phase 0 — Setup (2 days)

- [x] Install Python 3.12, uv, Git (Docker Desktop deferred to Phase 5); create the GitHub repo `Ferry-Batched-Model-Serving` with the folder layout from the Architecture section
- [x] `uv init`, add FastAPI, Uvicorn, PyTorch (CPU build), torchvision, transformers, pytest. Get the CPU build by pointing `torch` and `torchvision` at the `pytorch-cpu` index under `[tool.uv.sources]` in `pyproject.toml`; the default build is 2 GB+ and bloats the Docker image later
- [x] Write a one-paragraph README stating the goal and the planned experiments

**Done when:** `uv run pytest` passes on an empty test, and the repo is public.

### Phase 1 — Naive server + baseline numbers (week 1)

- [x] Write a Model interface: `load()`, `preprocess(inputs)`, `predict(batch)`, `postprocess(outputs)`
- [x] Implement it for ResNet-50 (image in, top-5 labels out) and DistilBERT SST-2 (text in, positive/negative out)
- [x] FastAPI endpoint `POST /predict/{model}` with no batching (the naive baseline). Be exact about what "naive" means: a plain `def` route runs in FastAPI's thread pool (about 40 threads), so requests run in parallel, each with its own model call. That parallel-unbatched server is the baseline for Experiment 1, because it is the fair comparison. Optionally add a one-at-a-time variant (a lock around the model call) as a second reference line
- [x] Set `torch.set_num_threads` explicitly and record the value; thread settings change every number you measure on CPU
- [x] `GET /health` endpoint
- [x] Locust script: N users sending images/text; record req/s and p50/p95/p99 latency at 1, 10, 50, 100 users. Send varied inputs (a folder of images, a list of sentences) rather than one file repeated
- [x] Keep Locust from stealing the server's CPU: run it with `--processes` on separate cores (or from a second machine), and record which cores each side used (Windows: `--processes` unsupported, so CPU affinity is used instead)
- [x] Save results to `results/baseline.csv`

**Done when:** you have baseline numbers written down. Every later phase is measured against them.

### Phase 2 — The dynamic batcher, the core (week 2)

- [x] Preprocess before queueing: decode the image or tokenize the text in the request's own handler (off the event loop), then enqueue the ready tensor. Otherwise the batcher decodes every input one by one and becomes the bottleneck
- [x] One `asyncio.Queue` per model; each request puts `(input, future)` on it and awaits the future
- [x] A background loop per model: take the first request, then keep collecting until `max_batch_size` is reached OR `max_wait_ms` has passed since the first request, whichever comes first
- [x] Run the whole batch in ONE model call, then set each request's future with its own result
- [x] Run model inference off the event loop (`asyncio.to_thread` or a thread pool) so the server keeps accepting requests. Use exactly one inference thread per model, so two batches never fight over the same CPU cores
- [x] DistilBERT batches: pad each batch to its longest sentence (dynamic padding, not a fixed 512), truncate input at 512 tokens, and log the padding overhead. Sorting or bucketing by length is an optional extra
- [x] Handle errors: one bad input fails only its own request, not the batch. Most bad inputs are rejected in preprocessing, before they reach a batch; if a whole batch call still raises, retry its requests one by one so only the bad one fails
- [x] Set expectations: on CPU, batching helps less than on GPU (expect roughly 1.5–3× for ResNet-50, not 10×). A modest gain is a valid result; say why in the README
- [x] Unit tests: batch never exceeds max size; a lone request still returns within `max_wait_ms` + inference time; results go back to the right caller
- [x] Re-run Locust and compare with the baseline

**Done when:** throughput is clearly higher than the baseline at 50+ users and tests pass.

**Status (Dec 16, 2026):** tests pass (39). At 50 users vs the tuned unbatched server (1 torch thread per request), repeated runs: DistilBERT batched ≈1.25× faster (140 vs 112 req/s); ResNet-50 batched ≈0.79× (22.5 vs 28.5 req/s). On this CPU, ten single-thread ResNet requests already keep every core busy, so one batched call cannot beat them. Done-when is met modestly for DistilBERT and not met for ResNet-50; details in `results/README.md`.

### Phase 3 — Reliability: backpressure, timeouts, cache (week 3)

- [x] Bounded queue (`max_queue_size`): when full, return HTTP 429 with a `Retry-After` header instead of queueing forever
- [x] Requests that never reach your code also need limits: start Uvicorn with `--limit-concurrency`, cap the upload size (for example 5 MB images, 2,000-character text), and set Pillow's `Image.MAX_IMAGE_PIXELS` so an oversized image cannot exhaust memory
- [x] Per-request timeout: a request that waits too long in the queue gets 504 and is skipped. It can only be dropped while still queued; once its batch is running it finishes. When forming a batch, skip any request whose future is already cancelled or done
- [x] Redis result cache keyed by a hash of model name + version + input; return cached results instantly. Add a setting to turn it off: the cache stays OFF in all five experiments, because repeated load-test inputs would turn every request into a cache hit and inflate the numbers. Measure the cache in its own small run (hit ratio and latency with a realistic repeat rate)
- [x] Graceful shutdown: finish in-flight batches before the server stops

**Done when:** at 2× the max load the server answers every request with 200 or 429 and never crashes.

**Status (Dec 17, 2026):** met for the batched server. Open-loop runs at 2× max throughput (DistilBERT ~280 req/s, queue 64; ResNet-50 ~45 req/s, queue 24), two runs each: 0 crashes, 0 5xx, 0 connection errors, 0 504s, every answer 200 or 429. The first run with ResNet at queue 64 gave ~23% 504s; the fix was a per-model bound sized by `queue + 2 × batch ≤ throughput × timeout` (the re-run also included 429-before-preprocessing, which showed no clear gain). Redis cache measured against a real Redis 7 (Docker, 10 users, 25% repeated inputs, 3 runs each, medians): hit ratio ~24%, hits 5-10 ms, throughput ~1.2x for both models, p50/p95 of all requests not improved, slightly worse (most are still misses, and misses got about 8-10% slower at p50). The run found that the `localhost` default made every cache call fail open on Windows; it is now `127.0.0.1`. Details in `results/README.md`.

### Phase 4 — Faster models + live model swap (weeks 4–5)

- [x] Export ResNet-50 to ONNX with `torch.onnx.export` and DistilBERT with Hugging Face Optimum. Keep the batch dimension dynamic: use `dynamic_axes` with the classic exporter, or `dynamic_shapes` with `dynamo=True`; pick one exporter and stick with it
- [x] Add an ONNX Runtime backend behind the same Model interface
- [x] INT8 quantization: dynamic for DistilBERT, static (with about 100 calibration images) for ResNet-50
- [x] Check accuracy loss on a small labelled sample: Imagenette or ImageNet-V2 for ResNet-50 (ImageNet-val itself is gated), SST-2 validation for DistilBERT
- [x] Model registry: `models/<name>/<version>/`; endpoint `POST /admin/models/{name}/activate/{version}` loads the new version in the background, then switches with no dropped requests. Swap the model reference only between batches, so in-flight batches finish on the old version, then free the old model. Protect every `/admin/*` route with a secret token (from an environment variable, never committed) before anything goes public

**Done when:** you have a table of PyTorch vs ONNX vs INT8 speed and accuracy, and a swap during a load test shows 0 failed requests.

Met: speed and accuracy tables in `results/README.md`, "Phase 4: PyTorch vs ONNX vs INT8"; the swap test (5 swaps under load, 0 failed of 6,737 requests) in the same section. Deviation: both models exported with `torch.onnx.export(dynamo=True)`, not Optimum (see docs/LEARNING.md, "Exporting").

### Phase 5 — Monitoring + Docker (week 6)

- [x] Metrics with prometheus_client: request count by model and status, latency histogram, queue length gauge, batch size histogram, cache hit ratio
- [x] Expose them at `/metrics`
- [x] `docker-compose.yml` with four services: api, redis, prometheus, grafana. Redis gets no `ports:` entry: it stays on the internal Compose network only. Grafana's admin password comes from `.env`, never the default `admin/admin`
- [x] Docker image: CPU-only PyTorch (from Phase 0), and model weights downloaded at build time or into a named volume, so `docker compose up` does not download them on every start
- [x] Grafana dashboard (exported as JSON into the repo): p50/p95/p99 latency, req/s, queue length, batch size, errors
- [x] GitHub Actions: lint + pytest on every push, Docker image build. Unit tests use a tiny dummy model so CI never downloads ResNet-50 or DistilBERT; tests with the real models are marked integration and run locally

**Done when:** `docker compose up` on a clean machine starts everything and the dashboard moves during a Locust run.

**Status (Dec 19, 2026):** end-to-end smoke test from a clean `docker compose down -v` + `build --no-cache` + `up -d` (4 min build, all four services up, api healthy, Prometheus target up, Grafana dashboard `ferry` provisioned with 7 panels). A 2-minute Locust run (20 users, both models) moved `ferry_requests_total`, the latency and batch-size histograms and `ferry_queue_length` in Prometheus; a live `distilbert` swap to `onnx-fp32` created a second `version` series; a short open-loop burst on ResNet-50 created `status="429"` (and some `504`) series. This is a laptop-in-Docker smoke test, not a benchmark; no numbers go in `results/`. Verified by eye in the Grafana UI during a 12-user Locust run: all 7 panels move, the swap shows as a second `distilbert` version series, the errors panel shows 429 and 504, and the cache panel shows "No data" because the cache is off by default. The real GitHub Actions run (50458562093) on `phase-5` is green (test job 39 s, docker job 2 m 25 s).

### Phase 6 — Experiments, deploy, write-up (weeks 7–8)

- [x] Run the five experiments in the Experiments section with fixed settings; save CSVs and plots in `results/`
- [x] Public demo from the laptop through a Cloudflare quick tunnel (no cloud, no cost); see docs/DEPLOY.md
- [x] All benchmark numbers come from the laptop, not the public demo: the tunnel adds network noise. The tunnel run is a smoke test only
- [x] README: architecture diagram, results table, plots, how to run, design decisions, limitations
- [x] Record a 2-minute demo video or GIF of the dashboard under load (`docs/demo.gif`: 30-user run with live ResNet-50 swaps torch -> onnx-int8 -> torch, 0 failures)
- [x] Write the final resume bullets with your real numbers (`docs/RESUME.md`)

**Done when:** a stranger can clone the repo, run one command and reproduce your main result.

**Status (Dec 20, 2026):** All five experiments done: 3 repeats per point, 216 runs overnight with 0 errors and 0 retries (Experiment 4 re-run twice since, below), CSVs and plots in `results/`, write-up in `results/README.md` ("Phase 6"). Headline: batching raised DistilBERT peak throughput from 125.3 to 148.0 req/s (1 worker) and 197.9 (5 batch workers); ResNet-50 gained nothing (unbatched 36.4 vs batched 28.9 req/s peak); static INT8 cut ResNet-50 p95 by 82%. Experiment 4 took three runs: the first (overnight, 56e79c1) measured a Locust artifact, one burst per second; the second (15:59, ae10717) had only the first request of each user spread out; the final run (17:32, 826f26b, 12 runs) has arrivals checked with client send times. Earlier runs are kept in `results/exp4_burst_artifact/` and `results/exp4_partial_fix/`, the diagnostic scripts in `scripts/diagnostics/`; the Phase 3 overload CSVs carry the burst artifact. Final result at 2x load with limits on: 0 crashes and 0 connection errors in 12 runs, p99 0.88-0.99 s (DistilBERT) and 2.3 s (ResNet-50) vs 11-12 s and about 11 s with limits off, served rate not lower (DistilBERT 118.93 vs 114.45 req/s); ResNet-50 at queue 64 got 12-16% 504s. Tunnel smoke test done (`results/tunnel_smoke.csv`, docs/DEPLOY.md). Demo GIF done (`docs/demo.gif`). Final review done; PR next.

### Phase 6b — Live demo page (2–3 days, end of week 8): DROPPED

**Ruling (Dec 20, 2026):** dropped. The project is for MS CS applications; admissions readers spend minutes per file and rarely open a live demo, and with no paid cloud the API is up only while the laptop runs the tunnel, under a URL that changes per start, so most visitors would see the offline view. `docs/demo.gif` shows the running system, and `docs/DEPLOY.md` keeps the tunnel setup for anyone who runs it. The time goes to a short tech report instead (to be planned after the Phase 6 PR). The original items stay below for the record.

A small web page that a recruiter or professor can open and understand in 10 seconds, without reading the API docs or Grafana.

- [ ] React page (Vite) with two tabs: upload an image for ResNet-50, type a sentence for DistilBERT
- [ ] Show each result with the time taken, the batch it joined and that batch's size, so the batching is visible
- [ ] "Simulate 100 users" button: calls a server-side `POST /demo/burst` endpoint that generates the 100 concurrent requests inside the server and streams back live throughput and p95 latency. Don't fire 100 requests from the browser: it sends only about 6 at a time to one host over HTTP/1.1, and the per-IP rate limit would block it anyway. Rate-limit `/demo/burst` itself (for example one burst per IP per minute)
- [ ] A link to the Grafana dashboard and the GitHub repo
- [ ] Add a `/demo/stats` endpoint and return batch info in API responses; allow the Vercel domain in CORS
- [ ] Rate limit the demo endpoints so the burst button cannot overload the server
- [ ] Host the page on Vercel (free); it calls the API through the tunnel URL over HTTPS
- [ ] When the instance is off, the page shows a "demo offline" notice and plays the recorded GIF instead

**Done when:** a friend opens the Vercel link on their phone, runs a prediction and the 100-user burst, and can tell you what batching did.

## Open questions (found in Phase 4, not yet resolved)

Each item names the phase where it should be settled. Details and numbers are in `results/README.md` ("Phase 4") and `docs/LEARNING.md` (Parts 6 and 6b).

- [x] **Phase 5:** Run the server as a single uvicorn worker: live-swap state lives in one process, so with several workers an activate call reaches only one of them. Pass `FERRY_ADMIN_TOKEN` when the container starts, never in the Dockerfile or image
- [x] **Phase 5:** Label metrics by the version that served each request (the `version` field), not by `/health`'s `backend`, which only shows the startup backend
- [x] **Before the Phase 6 benchmarks:** Background load is not caused by a plain CPU load or by the harness's psutil snapshots: it is just as high with the machine idle (1.1-2.3 cores, `scripts/probe_background.py`, two runs). `WmiPrvSE` is bursty (0.3-1.4 cores) and is queried by Dell agents and Windows' own services (the single client behind each burst, and WmiPrvSE under a real server plus Locust, were not tested); see `results/README.md` ("Background CPU before Phase 6"). Quit Dell apps and other windows for benchmark runs; keep `other_cpu_cores` recorded
- [x] **Phase 6, Experiments 1–3:** Batching loses to the naive server (1 thread per request, many in parallel) in 5 of 6 cases at 50 users; only PyTorch DistilBERT gains (1.21x). Untested hypotheses: one call over 10 threads scales worse than 10 one-thread calls; DistilBERT batches pad to the longest sentence. Try several smaller batches in parallel (for example 2–3 batch workers with 3–5 threads each)
  - Answered (Dec 20, Experiment 1, `FERRY_BATCH_WORKERS`): for DistilBERT, 5 workers x 2 threads gave 197.9 req/s at 50 users, 1.34x one worker on 10 threads and 1.62x naive, so one call over 10 threads does scale worse. For ResNet-50, 2 workers gave 31.1 vs 28.9 (one worker) and 30.2 (naive): the gap closes and multi-2 roughly matches naive (1.03x at 50 users), but naive's 36.4 peak at 10 users stays the best. Padding was not tested.
- [x] **Phase 6, Experiment 1:** Re-record the naive baselines (`baseline_threads1.csv`, `baseline.csv`): they were measured with thread spin-waiting on. Done as Experiment 1's naive mode (spinning off, 3 repeats, `exp1_batching.csv`): 30.2 (ResNet-50) and 122.1 (DistilBERT) req/s at 50 users; the old files are kept as recorded
- [x] **Before making DistilBERT INT8 a default:** Decided Dec 20, 2026: not a default; documented in README Limitations (use `onnx` fp32 where answers must not depend on load). Dynamic INT8 gives a different answer for 17 of 872 sentences depending on their batch-mates, and the cache keeps whichever answer came first. Options: serve fp32, try static INT8, or accept and document it
- [x] **Phase 6 (optional, skipped by ruling, done Dec 20, 2026 on request):** ResNet INT8 accuracy was calibrated and tested on the same 10 Imagenette classes; check on ImageNet-V2 for a general claim. Result: 69.53% vs 69.89% top-1 (-0.36 points), top-5 -0.08, on 10,000 images (`results/accuracy_imagenetv2.csv`)
- [x] **Phase 6, Experiment 4:** Why limits on shed DistilBERT load below capacity (run 2: 81.0-82.6 req/s served at 150 req/s with 45-46% 429). Answered (Dec 20): the load generator. Locust's `constant_throughput` paces from `_cp_last_run`, set at user creation, so 3c602af's random start delay only spread each user's first request and users fell back into one burst per second. Client send times showed it (variance/mean per 100 ms about 100). Fixed in 826f26b: variance/mean 1.0, 133 req/s served at 150 req/s, and in the final Experiment 4 limits on served as much as limits off. Details: `results/README.md`, "How Experiment 4 was fixed"
- [x] **Later (low priority):** Dec 20, 2026: the 409 guard now lasts as long as the loading thread (test `test_cancelled_swap_keeps_the_guard_until_the_load_ends`); freeing the old model on the event loop is documented in README Limitations. Review nits from chunk B: a swap call cancelled mid-load releases the 409 guard while the load continues; the old model is freed on the event-loop thread (millisecond blip)

## Experiments and metrics

Five experiments turn the project from "I built a server" into "I measured what each design choice buys". Run each one at least 3 times on the same machine and report the median.

| # | Question | Setup | Plot | Result line for the README |
|---|---|---|---|---|
| 1 | How much does batching help? | Parallel-unbatched baseline vs batcher; 1–200 users in Locust. The throughput peak here is the "max load" used in Experiment 4 | Throughput (req/s) vs users, two lines | "Batching raised peak throughput from X to Y req/s" |
| 2 | Which batch size is best? | `max_batch_size` = 1, 4, 8, 16, 32 at fixed load | p95 latency and throughput vs batch size | "Batch size N gave the best throughput under a Z ms p95 budget" |
| 3 | What does waiting cost? | `max_wait_ms` = 0, 2, 5, 10, 20, 50 | Throughput vs p95 latency curve | "Waiting 10 ms traded +A ms latency for +B% throughput" |
| 4 | Does backpressure keep it alive? | 2× max load at a fixed arrival rate (Locust `constant_throughput`), queue limit on vs off. Normal Locust users wait for each reply before sending again, so they slow down instead of overloading the server | Errors and p99 latency over time | "0 crashes and bounded p99 with backpressure vs N failures without" |
| 5 | Are ONNX and INT8 worth it? | PyTorch vs ONNX Runtime vs INT8, same batch settings | Bar chart of latency + accuracy table | "INT8 cut latency by C% with D% accuracy loss" |

### Metrics to record in every run

- **Throughput:** successful requests per second
- **Latency:** p50, p95 and p99 in milliseconds (averages hide the slow tail)
- **Error rate:** share of 429, 504 and 500 responses
- Average batch size actually formed and average queue length
- **Hardware:** CPU model, cores, RAM, and the commit hash, so results are reproducible

**Rule for honest results:** Redis cache off, varied inputs, Locust on separate cores from the server. Warm up for 30 seconds before measuring, keep other apps closed, keep the laptop plugged in on the same power mode for every run, watch for thermal throttling, and report the bad results too (for example, if INT8 hurt accuracy too much on ResNet-50).

## Deployment and costs

The whole project can cost close to zero: all development and experiments run on your laptop, and only the live demo uses the cloud.

Decision (Phase 6): no AWS. The public demo runs from the laptop through a Cloudflare quick tunnel: no card, no cost, and the benchmark numbers come from the laptop anyway. Steps, smoke tests and limits are in [docs/DEPLOY.md](DEPLOY.md).

### Safety rules

- Never commit `.env` files, the admin token or Grafana passwords; `.env` is in `.gitignore`.
- Per-IP rate limiting on `/predict` (`FERRY_RATE_LIMIT_PER_MIN`) is on for every public run.
- `/admin/*` routes require a secret token; without it anyone could swap your models.
- Only `/health` and `/predict/*` (plus `/demo/*` later) go through the tunnel, via the path filter. `/metrics` has no auth and `/admin/*`, `/docs` must stay unreachable.
- Redis is never reachable from outside (no `ports:` in Compose). Prometheus and the API port bind to `127.0.0.1`.
- Change Grafana's default `admin/admin` password; Grafana is never put behind the tunnel.
- Keep a short "How to run locally" section in the README, so reviewers can test it even when the demo is off.

## Resume, README and interviews

Add Ferry to the resume only after Phase 6, with real numbers in place of the brackets. Until then, keep LeaseGen for applications that close earlier.

### Resume entry (replaces LeaseGen)

**Ferry: High-Throughput ML Inference Server** | Python, FastAPI, asyncio, ONNX Runtime, Redis, Docker, Prometheus, Cloudflare Tunnel | GitHub | Live

- Built a model-serving system from scratch with a dynamic batcher, bounded request queue and backpressure; raised throughput from [X] to [Y] req/s at p95 latency under [Z] ms
- Kept the server stable at 2× overload (0 crashes vs [N] failures without backpressure) and swapped model versions live with zero failed requests
- Cut inference latency [A]% with ONNX Runtime and INT8 quantization at [B]% accuracy loss; tracked p50/p95/p99 latency, queue length and batch size in Grafana

### README checklist

- [x] One-line summary and a GIF of the dashboard under load at the top
- [x] Architecture diagram (Mermaid in the README; shows the tunnel, path filter and rate limit)
- [x] Results table and the five plots, each with one sentence of interpretation
- [x] `docker compose up` quick start that works on a clean machine
- [x] Design decisions: why asyncio, why size-or-timeout batching, why 429 instead of an unbounded queue
- [x] Limitations and what you would build next (GPU support, multiple workers sharing a Redis queue, autoscaling)
- [x] Credits: Triton and Ray Serve as the production systems the design follows

### Interview talking points

- **Latency vs throughput:** bigger batches raise throughput but each request waits longer; show your Experiment 3 curve.
- **Why p99 and not the average:** one slow request in a hundred still hurts users; averages hide it.
- **Backpressure:** rejecting early with 429 protects everyone already in the queue.
- **Why inference runs off the event loop:** a blocking model call would freeze every other request.
- **Scaling next:** several workers sharing a Redis queue behind a load balancer; autoscale on queue length.

**How it supports your MS application:** in the SOP, one sentence is enough: NeuroSeg shows you can build models, Ferry shows you can run them reliably at scale.

## Learning resources and sources

Read each resource just before the phase that needs it, not all at once.

| Phase | Resource | What to take from it |
|---|---|---|
| 1 | FastAPI tutorial | Endpoints, request bodies, async routes |
| 1 | Locust: running without the web UI | `--headless`, `-u`, `-r` and `--csv` for repeatable test runs |
| 2 | Ray Serve: dynamic request batching | The size-or-timeout rule: a batch goes when it is full or the wait time since the first request runs out |
| 2 | Triton: dynamic batcher | Max queue delay, max queue size and how production servers tune them |
| 2 | Triton conceptual guide, part 2 | A worked example of batching and concurrent model execution |
| 4 | PyTorch ONNX export | Keep the batch dimension dynamic (`dynamic_axes` with the classic exporter, `dynamic_shapes` with `dynamo=True`) |
| 4 | ONNX Runtime quantization | Dynamic vs static INT8, calibration data |
| 4 | Hugging Face: convert Transformers to ONNX | Exporting DistilBERT SST-2 with Optimum |
| 5 | prometheus_client: Histogram | Latency histograms with custom buckets |
| 6 | AWS Free Tier docs | Current credit-based free tier rules |
| Any | Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), ch. 7 Model Deployment and Prediction Service | The big picture of serving and why batching matters |

**Rule:** read the docs to understand the idea, then write the batcher yourself. Do not copy Ray Serve's or Triton's code; your own implementation is the point of the project.
