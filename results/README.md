# Benchmark results

Machine: Intel Core i5-13450HX (16 logical cores), 15.7 GB RAM, Windows 11, CPU-only PyTorch, laptop on AC power, Balanced plan. Server pinned to logical cores 0-9, Locust to 10-11, nothing on 12-15 (background apps keep those busy). A 10 s preflight aborts a run if the laptop is on battery or the benchmark cores are over 15% busy. Closed-loop load (`wait_time = 0`), 30 s warm-up run discarded, then 60 s measured, 1/10/50/100 users, varied inputs (50 JPEGs, 200 sentences). Runner commit f5ffac9. The main table is one run per point, and a later check showed the machine state drifted between sessions by up to 50%, so read the repeats section below before the table.

The benchmark scripts keep the machine awake while they run (`keep_awake()` in `scripts/run_baseline.py`), and a run with a gap over 3 s in Locust's per-second stats history means the machine froze: `run_onnx.py` discards and repeats it (`max_gap_s` column), `run_swap.py` exits non-zero. Runs before this check did not have it (see docs/LEARNING.md, "The machine went to sleep mid-benchmark").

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

## Phase 3 overload (`overload.csv`)

Setup: batched server (batch 8, wait 5 ms, 10 torch threads), same machine, core split and preflight as above (preflight passed, on AC). Docker Desktop was running during these runs; its visible processes used about 1% of one core in each measured window (`docker_cpu_pct`; a Hyper-V/WSL VM worker hidden from a non-admin user would not be counted). Open-loop load (`DistilbertOpenUser` / `ResnetOpenUser`, one request per user every 5 s, users spawned at users/5 per second so arrivals are even). Target = about 2x the batched max throughput from the repeats: 280 req/s DistilBERT (1,400 users), 45 req/s ResNet-50 (225 users). A fresh server per run, 30 s warm-up discarded, 60 s measured. Limits on = real defaults (queue 64, timeout 2,000 ms); off = queue 100,000, timeout 600,000 ms. Uvicorn ran with `--limit-concurrency 4096` and `--timeout-keep-alive 30` (reasons below). Runner commit 993f1a8: `uv run python -m scripts.run_overload`.

| model | limits | arrival req/s (target) | 200 | 429 | 504 | 5xx other / conn. errors | 200/s | 200 p50 / p95 / p99 (s) | server alive, /health ok | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| distilbert | on | 279.8 (280) | 4,056 | 12,687 | 0 | 0 / 0 | 67.6 | 0.79 / 1.70 / 1.90 | yes, yes | 900 |
| distilbert | on (repeat) | 280.8 (280) | 5,008 | 11,792 | 0 | 0 / 0 | 83.5 | 0.54 / 0.89 / 1.00 | yes, yes | 910 |
| distilbert | off | 98.4 (280, not reached) | 5,856 | 0 | 0 | 0 / 0 | 97.6 | 12.0 / 16.0 / 17.0 | yes, yes | 933 |
| resnet50 | on | 44.4 (45) | 1,250 | 794 | 597 | 0 / 0 | 20.8 | 1.9 / 2.5 / 2.6 | yes, yes | 1,316 |
| resnet50 | on (repeat) | 44.3 (45) | 1,163 | 838 | 638 | 0 / 0 | 19.4 | 1.9 / 2.5 / 2.5 | yes, yes | 1,269 |
| resnet50 | off | 16.5 (45, not reached) | 975 | 0 | 0 | 0 / 0 | 16.3 | 12.0 / 14.0 / 15.0 | yes, yes | 1,292 |

What this shows, and no more:
- The server never crashed: no 5xx, no connection errors, /health answered after every run. RSS, read once at the end of each run, was about 0.9 GB (DistilBERT) and 1.3 GB (ResNet) with limits on or off; memory was not tracked during the run.
- DistilBERT meets the Phase 3 "Done when" (every answer 200 or 429) at 2x load. ResNet-50 does not: about 23% of requests got 504. With ResNet at about 20 req/s, a full queue of 64 takes about 3 s to drain, longer than the 2 s timeout, so a request admitted at the back of the queue times out instead of being turned away with 429. Counting the running batch and the batch being collected (8 each) ahead of the queue, a bound of about 20 x 2 - 16 = 24 should turn those 504s into 429s; tested in the re-run below (0 504s in two runs).
- With limits on, the 200 rate under overload is below the closed-loop max: 68-84 req/s vs about 140 for DistilBERT, about 20 vs 22.5 for ResNet. Rejecting cost work too: in the server at 993f1a8 each request was decoded/tokenized before the queue check, and the event loop handles 280 req/s. The two DistilBERT limits-on runs differ by about 20% in 200/s and 2x in p95, so treat single numbers loosely.
- Limits off: nothing is rejected but every request waits 12-17 s. Once responses take longer than the 5 s send period, each user sends its next request as soon as the last returns, so the load becomes closed loop and the 2x arrival rate was not reached (98 and 16.5 req/s). These rows show the latency cost of an unbounded queue, not behavior at 2x. DistilBERT limits-off gave more 200/s (97.6) than limits-on; a likely reason (not tested) is the rejection overhead above.

Two settings had to change from the README's server command for this test to measure the queue:
- `--limit-concurrency 512` counts open connections, and each Locust user keeps one open. A 25 s DistilBERT probe at 1,400 users with 512 got 4,402 Uvicorn 503s out of 7,000 requests. Not used for the table.
- Uvicorn's default keep-alive timeout is 5 s, the same as each user's send period, so the server closed idle connections just as clients reused them. A 30 s probe with the default got 117 connection resets/aborts out of 8,383 requests, in bursts; with `--timeout-keep-alive 30` it got none. Real clients with a different request pattern would see this less, but any client reusing a connection idle for about 5 s can hit it.

Follow-up (measured in the re-run below): these results led to three changes after commit 3d2f941. The server now refuses with 429 before preprocessing when a model's queue is full (7a253af); `FERRY_MAX_QUEUE_SIZE_<MODEL>` sets a per-model bound, with the sizing rule in the main README (7a253af; the runner records the bound actually used, 38fd604); and the README server command now has `--timeout-keep-alive 30`. The table above was measured before these changes.

### Re-run after fixes (`overload_rerun.csv`, `overload_rerun_distilbert.csv`)

Setup: server and runner at commit 6ebe6d7 (includes 7a253af, 38fd604), limits on only, everything else as above (preflight passed, on AC, Docker Desktop running, its visible processes about 1% of one core per measured window). ResNet-50 with `FERRY_MAX_QUEUE_SIZE_RESNET50=24`, DistilBERT at the default 64; `max_queue` in the CSVs is read back from `/health` and says 24 and 64. Two runs per model, a fresh server each.

```powershell
$env:FERRY_MAX_QUEUE_SIZE_RESNET50="24"
uv run python -m scripts.run_overload --models resnet50 --users resnet50=225 --limits on,on --out overload_rerun.csv
Remove-Item Env:FERRY_MAX_QUEUE_SIZE_RESNET50
uv run python -m scripts.run_overload --models distilbert --users distilbert=1400 --limits on,on --out overload_rerun_distilbert.csv
```

| model | limits | arrival req/s (target) | 200 | 429 | 504 | 5xx other / conn. errors | 200/s | 200 p50 / p95 / p99 (s) | server alive, /health ok | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| distilbert | on (queue 64) | 280.6 (280) | 5,006 | 11,794 | 0 | 0 / 0 | 83.4 | 0.47 / 0.78 / 0.89 | yes, yes | 895 |
| distilbert | on (queue 64, repeat) | 280.5 (280) | 5,180 | 11,620 | 0 | 0 / 0 | 86.3 | 0.50 / 0.83 / 0.95 | yes, yes | 894 |
| resnet50 | on (queue 24) | 44.7 (45) | 1,317 | 1,359 | 0 | 0 / 0 | 22.0 | 1.4 / 1.9 / 2.1 | yes, yes | 1,191 |
| resnet50 | on (queue 24, repeat) | 44.7 (45) | 1,191 | 1,485 | 0 | 0 / 0 | 19.9 | 1.7 / 2.1 / 2.3 | yes, yes | 1,165 |

What this shows, and no more:
- ResNet-50 now meets the Done-when: every answer was 200 or 429 in both runs (0 of 5,352 got 504, against about 23% before). The 200 rate did not drop: 22.0 and 19.9 req/s vs 20.8 and 19.4 before. p50 for 200s fell from 1.9 s to 1.4-1.7 s, since requests wait behind a shorter queue. p99 of the 200s (2.1-2.3 s) is above 2 s because it includes preprocessing and the request's own batch run, which the queue timer does not cover; the margin on the queue wait itself was not measured, and 24 held in these two runs only.
- DistilBERT still meets the Done-when (0 504). 200/s was 83.4 and 86.3, vs 67.6 and 83.5 before. Both new runs are at the top of the old range, and the two new runs agree more closely (about 3% apart vs about 20%), but the old repeat already reached 83.5, so with two runs each this is not a clear improvement from the 429-before-preprocessing change. It is still well below the closed-loop max of about 140 req/s.
- No 5xx, no connection errors, server alive and /health ok after every run.

## Phase 3 cache against a real Redis (`cache.csv`)

Setup: batched server (batch 8, wait 5 ms, 10 torch threads, Phase 1-2 queue settings from `start_server`), same machine, core split and preflight as above (preflight passed, on AC). Redis 7 (`redis:7-alpine`) in Docker Desktop on WSL2, bound to 127.0.0.1 only, flushed before every run. Closed loop, 10 users, `DistilbertCacheUser` / `ResnetCacheUser`: each request repeats an input sent earlier (picked uniformly from everything sent so far in that Locust process) with probability 0.25, otherwise sends a new unique one (a sentence plus a random 8-hex tag; an image plus 8 random bytes after the JPEG end marker, same picture, new key). The cache-off runs send the same workload to a server without the cache. Off and on alternate, 3 runs each, a fresh server per run, 30 s warm-up discarded, 60 s measured. Runner commit 3faf0b2: `uv run python -m scripts.run_cache`. The tag adds about 6 tokens to DistilBERT inputs (13.1 -> 18.9 on average), and these runs use 10 users, so absolute numbers are not comparable with `batched.csv`; only off vs on here is. The trailing JPEG bytes decode to the identical picture (checked on all 50 images).

Why 25% repeats: the load-test sets are 200 sentences and 50 images, so sending them as-is would give a hit ratio near 100% and measure Redis only. A quarter of traffic repeating is an assumption, not a measured production rate; it is a middle case between "every input is new" (the cache only costs) and a small fixed set (every request hits).

Medians of 3 runs (all runs in `cache.csv`; latencies in ms):

| model | cache | req/s | hit ratio | p50 / p95 / p99 all | hit p50 / p95 | miss p50 / p95 | Docker CPU (% of one core) |
|---|---|---|---|---|---|---|---|
| distilbert | off | 96.1 | 0 | 100 / 130 / 150 | - | 100 / 130 | 9 |
| distilbert | on | 116.5 (1.21x) | 24.4% | 110 / 130 / 150 | 5 / 9 | 110 / 130 | 42 |
| resnet50 | off | 20.4 | 0 | 480 / 590 / 640 | - | 480 / 590 | 10 |
| resnet50 | on | 24.3 (1.19x) | 23.8% | 510 / 620 / 680 | 10 / 15 | 520 / 640 | 18 |

What this shows, and no more:
- Hit ratio was close to the 25% repeat rate (23.8-25.1% except one ResNet run at 20.9%, which is about 3 standard deviations low for 1,241 requests and not explained; a repeat of an input whose first request is still running is also a miss). A hit is answered in 5 ms (DistilBERT) and 10 ms (ResNet, which uploads about 56 KB per request) at p50, against 100-500 ms for a model call.
- Throughput rose about 20% for both models; the ideal for 24% hits is 1 / 0.76 = 1.32x. It fell short of that because the server answered fewer misses per second with the cache on (req/s x (1 - hit ratio), medians: DistilBERT 96.1 -> 88.1, ResNet 20.4 -> 18.5, about 8-9% fewer). With 10 closed-loop users almost always waiting on a miss, miss latency is about 10 / miss rate, so the same drop shows up as misses taking longer (+10 ms DistilBERT, +40 ms ResNet at p50). Likely causes, not separated: each miss now makes two Redis calls through Docker's port forwarding, and Docker's extra CPU (below) is not pinned away from the server cores. p50 and p95 over all requests did not fall: with 76% misses, the median request is a miss. The cache helps the repeated requests and total throughput, not the latency of new inputs.
- The first ResNet cache-on run gave no gain (20.9 req/s, miss p95 860 ms); the other two gave 24.3 and 25.3. Not explained; the median uses all three.
- Over the 6 cache-on runs (25,096 measured requests plus warm-ups), 1 Redis `get` timed out (over 0.5 s), during a DistilBERT warm-up, and was served as a miss, as designed (`results/raw/cache_run.log`).
- Docker Desktop's visible processes used about 42% of one core during DistilBERT cache-on runs (about 9% with the cache off). That CPU is not pinned away from the benchmark cores, so it may take CPU from the server during cache-on runs (see the miss rate above).
- Before this run the default `FERRY_REDIS_URL` was `redis://localhost:6379/0`. On this Windows machine `localhost` tries IPv6 `::1` first and took about 2 s to fall back to 127.0.0.1, longer than the 0.5 s timeout, so every cache call failed open (a 15 s smoke test: 0 hits, every request about 1.1 s). The default is now `redis://127.0.0.1:6379/0` (9159c2c). The fakeredis tests could not catch this.
