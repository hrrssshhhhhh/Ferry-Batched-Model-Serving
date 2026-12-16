# Benchmark results

Machine: Intel Core i5-13450HX (16 logical cores), 15.7 GB RAM, Windows 11, CPU-only PyTorch, laptop on AC power, Balanced plan. Server pinned to logical cores 0-9, Locust to 10-11, nothing on 12-15 (background apps keep those busy). A 10 s preflight aborts a run if the laptop is on battery or the benchmark cores are over 15% busy. Closed-loop load (`wait_time = 0`), 30 s warm-up run discarded, then 60 s measured, 1/10/50/100 users, varied inputs (50 JPEGs, 200 sentences). Runner commit f5ffac9. The main table is one run per point, and a later check showed the machine state drifted between sessions by up to 50%, so read the repeats section below before the table.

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

## Settled numbers: repeats at 50 users (`repeats_50users.csv`)

Same settings, core split and warm-up/measure lengths as the table, same session, runs alternated naive, batched, naive, batched (runner commit 0fc5d69 plus the `--models`/`--users` filter flags added in the review commit; repeat command: `run_baseline.py $C --models resnet50 --users 50 --torch-threads 1` and `... --mode batched --torch-threads 10`). Tuned naive = 1 torch thread; batched = batch 8, wait 5 ms, 10 threads.

| model | tuned naive req/s (median, min-max) | batched req/s (median, min-max) | batched / naive |
|---|---|---|---|
| resnet50 (3 runs each) | 28.5 (28.3-28.5) | 22.5 (22.0-23.6) | 0.79x |
| distilbert (2 runs each) | 112.4 (111.1-113.6) | 140.4 (137.9-143.0) | 1.25x |

What this shows, and no more: on this CPU, with these settings, batching is about 20% slower than the tuned unbatched server for ResNet-50 and about 25% faster (p95 about 0.45 s vs 0.52 s) for DistilBERT at 50 users. The "Done when" target (clearly higher than baseline at 50+ users) is met only modestly for DistilBERT and not met for ResNet-50. A likely reason for ResNet (not tested): 10 independent one-thread requests already keep all 10 server cores busy, while one batched call spreads a batch over 10 intra-op threads, which scales less efficiently. For DistilBERT, short sentences give small matrix multiplies that gain from being grouped.

The single-run table above is therefore unreliable in its tuned-naive column: it recorded 18.9 (ResNet) and 80.9 (DistilBERT) at 50 users, while the repeats measured 28.5 and 112. The earlier "1.8x" DistilBERT and "0.90x" ResNet ratios came from those low values and should not be quoted. `baseline_threads1.csv` should be re-recorded before it is used as the Experiment 1 baseline (not done here).

Settings probe (ResNet-50, 50 users, one run each): batch 16 / wait 10 ms gave 24.8 req/s and batch 4 / wait 5 ms gave 24.6 req/s, versus 17.0 for batch 8 / wait 5 ms in the main run. Given the repeats (batch 8 / wait 5 ms: 22.0-23.6), those probes are within normal spread and show no better setting.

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
