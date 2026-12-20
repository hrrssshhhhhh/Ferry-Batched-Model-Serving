# Ferry: resume entry and pitch

Every number below comes from a CSV in `results/` (medians of 3 runs on one laptop CPU, i5-13450HX), a diagnostic file in `results/raw/diag_2026-12-20/` or a commit message; each source is listed under the entry.

## Resume entry

**Ferry: High-Throughput ML Inference Server** | Python, FastAPI, asyncio, ONNX Runtime, Redis, Docker, Prometheus, Grafana, Cloudflare Tunnel | GitHub | Demo GIF

- Built a model-serving system from scratch (dynamic batcher, Prometheus/Grafana, Docker Compose, CI, public demo through a Cloudflare tunnel with a per-IP rate limit); with parallel batch workers, raised DistilBERT peak throughput from 125 to 197 req/s (1.57x over a parallel unbatched baseline) at 360 ms p95 with 50 concurrent users
- Cut ResNet-50 p95 latency 82% (2,200 to 390 ms) and raised throughput 5.5x with ONNX Runtime static INT8, at 0.36 points of top-1 accuracy on 10,000 ImageNet-V2 images across all 1,000 classes (69.53% vs 69.89%); swapped model versions live under load with 0 failed of 6,737 requests
- Ran a 216-run benchmark suite (pinned cores, preflight checks, 3 repeats, medians) and reported negative results: batching did not beat the unbatched server for ResNet-50 on CPU (28.9 vs 36.4 req/s peak)
- Kept the server up under 2x overload with bounded queues and 429 backpressure: 12 of 12 runs with 0 crashes and 0 connection errors, DistilBERT p99 under 1 s vs 11-12 s without limits, at no throughput loss (118.9 vs 114.4 req/s served)
- Traced a false "server sheds below capacity" result to a two-step bug in the Locust load generator (bursts once per second, then a pacing clock that undid the first fix); after logging client send times and fixing both, arrival burstiness (variance/mean per 100 ms) fell from about 100 to 1.0 and served throughput at 150 req/s rose from 79-83 to 133 req/s

Source of each number:
- 125 / 197 req/s, 360 ms p95: `exp1_batching.csv`, DistilBERT naive peak 125.33 (10 users), multi-5 peak 197.88 at 50 users with p95 360 ms; 197.88 / 125.33 = 1.579, written as 1.57x to avoid rounding up.
- 82%, 2,200 / 390 ms, 5.5x: `exp5_backends.csv`, ResNet-50 torch p95 2,200, onnx-int8 p95 390, req/s 26.23 vs 146.44 (5.58x, written as 5.5x to avoid rounding up).
- 69.53% / 69.89%: `accuracy_imagenetv2.csv` (87.44% / 87.18% on Imagenette: `accuracy.csv`). 0 of 6,737: `swap.csv`.
- 216 runs: all rows of `exp1`-`exp5` CSVs. 28.9 vs 36.4: `exp1_batching.csv`, ResNet-50 batched peak 28.93, naive peak 36.39.
- Overload bullet, all from `exp4_backpressure.csv` (run 3, commit 826f26b): 12 of 12 runs, 0 crashes, 0 connection errors = `server_alive` True, `n_conn_err` 0 and `n_5xx_other` 0 in every row. Not "0 5xx": ResNet-50 at the default queue of 64 got 376-514 504s per run. DistilBERT p99 of 200s with limits on 880-990 ms (so "under 1 s"), limits off 11,000-12,000 ms. Served = `n_200` / 60: DistilBERT limits on median 118.93, off 114.45, written as 118.9 and 114.4 (not rounded up); the ranges overlap (117.17-119.72 vs 112.27-118.50), so the claim is "no loss", not a gain.
- Load-generator bullet: the two steps are commits 3c602af and 826f26b (`results/README.md`, "How Experiment 4 was fixed"). "about 100 to 1.0": variance/mean of requests sent per 100 ms (1.0 for a random stream), about 100 before 826f26b and 1.0 after, DistilBERT, limits on, 150 req/s; from the commit message of 826f26b and the ledger, where the pre-fix client log was later overwritten (post-fix: `shed2_sent.json`, after the 10 s ramp). "79-83 to 133": served 200s per second at the same setup, pre-fix 79-83 (commit message; the 16:20 diagnostic in `exp4_diag_night.jsonl` gave 81.0 and 82.6), post-fix 133 (commit message; `shed2_dump.json` after the ramp gives 132.2). The later check in `exp4_diag_fixed.jsonl` gave 131.5 and 125.6 at a measured 143.5 and 143.7 req/s arrival.

## 30-second pitch

Ferry is a model-serving server I wrote from scratch in Python: it batches concurrent requests for ResNet-50 and DistilBERT, sheds overload with 429s instead of an endless queue, swaps model versions live, and has Prometheus, Grafana, Docker and a public demo. The interesting part is the measurements. On a laptop CPU, batching gave DistilBERT 1.57x more throughput once I split the cores across several smaller batches, but it never beat ten parallel single requests for ResNet-50, and I have a likely reason I have not tested yet. INT8 quantization was the biggest win, 5.5x for ResNet-50 for 0.36 points of top-1 accuracy, measured on 10,000 images across all 1,000 ImageNet classes. Under 2x overload, bounded queues kept it up in every run with a sub-second p99 and no throughput lost. And I caught my own load generator lying twice: Locust sent the "steady" overload as bursts, and my first fix was undone by its pacing clock. I only saw the second problem when I logged the send times directly instead of trusting that the headline number had improved.
