# Benchmark results

Machine: Intel Core i5-13450HX (16 logical cores), 15.7 GB RAM, Windows 11, CPU-only PyTorch, laptop on AC power, Balanced plan. Server pinned to logical cores 0-9, Locust to 10-11, nothing on 12-15 (background apps keep those busy). A 10 s preflight aborts a run if the laptop is on battery or the benchmark cores are over 15% busy. Closed-loop load (`wait_time = 0`), 30 s warm-up run discarded, then 60 s measured, 1/10/50/100 users, varied inputs (50 JPEGs, 200 sentences). Runner commit f5ffac9. One run per point, so treat differences under about 20% as noise.

Lines compared (req/s / p95 in seconds):

| model | users | untuned naive (10 torch threads) | tuned naive (1 thread, `baseline_threads1.csv`) | batched (batch 8, wait 5 ms, 10 threads, `batched.csv`) |
|---|---|---|---|---|
| resnet50 | 1 | 13.4 / 0.13 | 10.2 / 0.11 | 10.6 / 0.15 |
| resnet50 | 10 | 12.4 / 1.10 | 30.5 / 0.53 | 16.4 / 0.87 |
| resnet50 | 50 | 5.9 / 12.0 | 18.9 / 3.70 | 17.0 / 3.70 |
| resnet50 | 100 | 5.3 / 27.0 | 17.8 / 7.10 | 17.1 / 7.00 |
| distilbert | 1 | 65.8 / 0.02 | 32.3 / 0.05 | 35.8 / 0.04 |
| distilbert | 10 | 71.7 / 0.22 | 93.5 / 0.15 | 140.3 / 0.09 |
| distilbert | 50 | 43.4 / 1.40 | 80.9 / 0.78 | 144.4 / 0.42 |
| distilbert | 100 | 42.7 / 2.80 | 78.5 / 1.50 | 141.3 / 0.81 |

Batched vs tuned naive: DistilBERT 1.79x at 50 users and 1.80x at 100 users. ResNet-50 0.90x at 50 and 0.96x at 100, so no gain.

Why: the tuned naive server (one torch thread per request, many requests in parallel) already keeps all cores busy, which is also why the untuned 10-thread line is the one that collapses (oversubscribed). Batching can only win by making each core do more useful work per call. For DistilBERT it does: short sentences make small matrix multiplies that run faster together, and the p95 latency halves. For ResNet-50 on CPU a convolution on one image already fills a core, so a batch of 8 costs about 8x a single image and there is nothing to amortise. This is the expected CPU result (roughly 1.5-3x for ResNet-50 was the hope; GPUs would gain far more). Honest caveat: ResNet batched is not better than tuned naive in this run, and it is worse at 10 users (16 vs 31 req/s) because it waits for the batch window and one inference thread serves everyone.

Settings probe (ResNet-50, 50 users, one run each, same machine state): batch 16 / wait 10 ms gave 24.8 req/s (p95 2.6 s) and batch 4 / wait 5 ms gave 24.6 req/s (p95 2.2 s), both above the 17.0 of batch 8 / wait 5 ms and above tuned naive (18.9). Two different settings landing on the same number suggests the 17.0 was a slow run, so the ResNet comparison is within run-to-run noise and the true ResNet gain, if any, is small. A repeat of the main run would be needed to say more.

`baseline.csv` (untuned naive) was re-recorded on AC with 10 torch threads (= server cores) and replaces the Phase 1 file, which was probably recorded on battery or busy cores. CPU usage was not recorded; expect batched mode to use fewer total cycles per request only where it wins on throughput.

Reproduce (about 40 minutes, laptop on AC, close other apps):
```
uv run python scripts/make_loadtest_data.py
C="--server-cores 0-9 --locust-cores 10-11"
uv run python scripts/run_baseline.py $C --torch-threads 1 --out baseline_threads1.csv
uv run python scripts/run_baseline.py $C --torch-threads 10 --out baseline.csv
uv run python scripts/run_baseline.py $C --mode batched --torch-threads 10
```
The `mode` column is naive-server concurrency (`parallel`); `server_mode` is read from `/health` and says naive or batched.
