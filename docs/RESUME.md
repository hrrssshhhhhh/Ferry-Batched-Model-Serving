# Ferry: resume entry and pitch

Every number below comes from a CSV in `results/` (medians of 3 runs on one laptop CPU, i5-13450HX, unless marked).

## Resume entry

**Ferry: High-Throughput ML Inference Server** | Python, FastAPI, asyncio, ONNX Runtime, Redis, Docker, Prometheus, Grafana, Cloudflare Tunnel | GitHub | Demo GIF

- Built a model-serving system from scratch with a dynamic batcher, bounded per-model queues and 429 backpressure; with parallel batch workers, raised DistilBERT peak throughput from 125 to 197 req/s (1.57x over a parallel unbatched baseline) at 360 ms p95 with 50 concurrent users
- Cut ResNet-50 p95 latency 82% (2,200 to 390 ms) and raised throughput 5.5x with ONNX Runtime static INT8, with no measurable top-1 loss on Imagenette (87.44% vs 87.18%); swapped model versions live under load with 0 failed of 6,737 requests
- Ran a 216-run benchmark suite (pinned cores, preflight checks, 3 repeats, medians) and reported negative results: batching did not beat the unbatched server for ResNet-50 on CPU (28.9 vs 36.4 req/s peak)
- Found a load-generator artifact (Locust sent a "steady" open-loop rate as one burst per second) that made the server look 20% slower under overload (82 vs 103 req/s, single diagnostic runs); at 2x overload with backpressure, kept the server up in 12 of 12 runs (0 crashes, 0 connection errors) and held DistilBERT p99 at 0.77 s vs 10 s without it
- Shipped with Prometheus/Grafana (p50/p95/p99, queue length, batch size), Docker Compose and GitHub Actions CI; public demo through a Cloudflare tunnel behind a path filter and a per-IP rate limit

Source of each number:
- 125 / 197 req/s, 360 ms p95: `exp1_batching.csv`, DistilBERT naive peak 125.33 (10 users), multi-5 peak 197.88 at 50 users with p95 360 ms; 197.88 / 125.33 = 1.579, written as 1.57x to avoid rounding up.
- 82%, 2,200 / 390 ms, 5.5x: `exp5_backends.csv`, ResNet-50 torch p95 2,200, onnx-int8 p95 390, req/s 26.23 vs 146.44 (5.58x, written as 5.5x to avoid rounding up).
- 87.44% / 87.18%: `accuracy.csv`. 0 of 6,737: `swap.csv`.
- 216 runs: all rows of `exp1`-`exp5` CSVs. 28.9 vs 36.4: `exp1_batching.csv`, ResNet-50 batched peak 28.93, naive peak 36.39.
- 82 vs 103 req/s: same-session diagnostic on 2026-12-20 (DistilBERT, limits on, 2x load, one run before and one after commit 3c602af: 82.3 and 102.8); not in a CSV. 82.3 / 102.8 = 0.80. The 3-run medians point the same way but come from different sessions (night vs day): 81.9 in `exp4_burst_artifact/exp4_backpressure.csv`, 96.70 in `exp4_backpressure.csv`.
- 12 of 12 runs, 0 crashes, 0 connection errors: `exp4_backpressure.csv`, `server_alive` True, `n_conn_err` 0 and `n_5xx_other` 0 in every row. Not "0 5xx": ResNet-50 at the default queue of 64 got 272-293 504s per run.
- 0.77 s vs 10 s: `exp4_backpressure.csv`, DistilBERT p99 of 200s, limits on 710-770 ms (worst run quoted), limits off 10,000 ms in all 3 runs.
- Not claimed: higher throughput from backpressure. DistilBERT served 96.70 req/s with limits on vs 128.47 off (medians); ResNet-50 28.77 vs 27.32.

## 30-second pitch

Ferry is a model-serving server I wrote from scratch in Python: it batches concurrent requests for ResNet-50 and DistilBERT, sheds overload with 429s instead of an endless queue, swaps model versions live, and has Prometheus, Grafana, Docker and a public demo. The interesting part is the measurements. On a laptop CPU, batching gave DistilBERT 1.57x more throughput once I split the cores across several smaller batches, but it never beat ten parallel single requests for ResNet-50, and I have a likely reason I have not tested yet. INT8 quantization was the biggest win, 5.5x for ResNet-50 with no measurable accuracy loss on a 10-class test set. And I caught my own load generator sending traffic in bursts, which had made the server look 20% slower under overload than it was (one diagnostic run before and after the fix).
