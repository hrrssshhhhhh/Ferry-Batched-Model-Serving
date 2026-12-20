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

Superseded for the batched-vs-naive comparison: these repeats ran with thread spin-waiting on (the default then), which slowed batched mode (docs/LEARNING.md, "Thread spin-waiting"). The Phase 4 runs below, with spinning off and both modes in the same session, measured PyTorch batched / naive at 0.93x for ResNet-50 (27.9 vs 29.9 req/s) and 1.21x for DistilBERT (142.7 vs 118.2). Use those; this section is kept as recorded.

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

**Correction (2026-12-20).** The "rejection overhead" explanation in the two bullets above is wrong, and so is the setup's "arrivals are even". The low limits-on 200 rate was a load-generator artifact: Locust starts `floor(spawn_rate)` users together on each 1 s tick and `constant_throughput` keeps each user's phase, so the open loop arrived as one burst per second, not a steady rate. With limits on, each burst filled the queue, the rest got 429, the server drained the admitted requests and then sat idle until the next burst. Limits off absorbed the bursts in the unbounded queue, which is why it served more. The fix took two commits: 3c602af spread each user's first request, and 826f26b stopped Locust's pacing clock from pulling users back into their bursts after that; see "How Experiment 4 was fixed" under Phase 6 below. `overload.csv`, `overload_rerun.csv` and `overload_rerun_distilbert.csv` carry the same burst artifact: "no crash, no 5xx, no connection errors" still stands (bursts are a harder load than a steady rate), but their 429 and 504 counts were measured under bursts, and their limits-on 200/s understates what the server serves at a steady 2x rate. The ResNet queue bound of 24 and the "about 20 / 84 req/s under overload" figures in the main README's sizing rule come from these runs too. The old text is kept as recorded.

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

## Phase 4: PyTorch vs ONNX vs INT8 (`onnx.csv`, `onnx_naive.csv`, `onnx_rerun.csv`, `accuracy.csv`)

Settings: ResNet-50 and DistilBERT, 50 closed-loop users, server on cores 0-9, Locust on 10-11, 30 s warm-up discarded, 60 s measured, cache off, Phase 1-2 queue settings, a fresh server per run, 3 runs per point with the backend order rotated each repeat, on AC. Batched = batch 8, wait 5 ms, 10 inference threads; naive = unbatched, each request its own `predict` call on 1 inference thread, many in parallel (the Phase 1 "tuned naive" server). Thread spin-waiting off in every run (ORT `allow_spinning=0`, `OMP_WAIT_POLICY=PASSIVE`, recorded as `omp_wait_policy`). ONNX Runtime 1.32.0. Backends: `torch` (PyTorch eager), `onnx` (ONNX Runtime fp32), `onnx-int8` (static INT8 for ResNet-50, dynamic INT8 for DistilBERT). Batched and naive passes at commit 3f1f770, the one re-run at c362f0f; each row records its commit and the export's `onnx_sha`.

Speed, medians of 3 runs (all runs in the CSVs). Ratio = req/s median / PyTorch batched median for the same model.

| model | backend | mode | req/s median (min-max) | p95 median (ms) | vs PyTorch batched |
|---|---|---|---|---|---|
| resnet50 | torch | batched | 27.9 (26.5-28.6) | 2,000 | 1.00x |
| resnet50 | torch | naive | 29.9 (29.7-29.9) | 2,200 | 1.07x |
| resnet50 | onnx | batched | 51.0 (48.3-52.8) | 1,100 | 1.83x |
| resnet50 | onnx | naive | 55.8 (55.4-55.9) | 1,300 | 2.00x |
| resnet50 | onnx-int8 | batched | 141.7 (140.7-142.5) * | 400 | 5.07x |
| resnet50 | onnx-int8 | naive | 162.8 (160.3-165.4) | 480 | 5.82x |
| distilbert | torch | batched | 142.7 (135.9-143.3) | 420 | 1.00x |
| distilbert | torch | naive | 118.2 (114.2-119.1) | 500 | 0.83x |
| distilbert | onnx | batched | 152.8 (141.3-153.8) | 400 | 1.07x |
| distilbert | onnx | naive | 181.4 (181.3-181.6) | 490 | 1.27x |
| distilbert | onnx-int8 | batched | 272.3 (258.5-306.2) | 240 | 1.91x |
| distilbert | onnx-int8 | naive | 621.9 (619.1-631.8) | 98 | 4.36x |

\* Includes the re-run in `onnx_rerun.csv` in place of an invalid run (below). No request failed in any run.

Naive / batched for the same backend: ResNet-50 1.07x (torch), 1.09x (onnx), 1.15x (onnx-int8); DistilBERT 0.83x (torch), 1.19x (onnx), 2.28x (onnx-int8).

Invalid run, replaced: `onnx.csv` row resnet50 / onnx-int8 / batched / run 2 (12.01 req/s) is invalid and kept only as recorded. The laptop entered Windows Modern Standby from 15:48:45 to 15:55:20 (System log, Kernel-Power 506/507): Locust's per-second history for that run has a 390 s gap and its slowest request took 390 s, while its p50 of 340 ms implies about 140 req/s at 50 users. It was re-run with the fixed script (keep-awake plus gap check) as `onnx_rerun.csv`: 141.7 req/s, `max_gap_s` 2. The batched pass ran before the gap check existed (no `max_gap_s` column); every measured stats history of the batched and naive passes was checked afterwards, and only that run had a gap over 2 s. See docs/LEARNING.md, "The machine went to sleep mid-benchmark".

Background CPU: other processes used 2.3-4.1 cores (median 3.2) during the valid runs (`other_cpu_cores`; the frozen run shows 0.35). Most of it was the WMI CIMWin32 provider (`WmiPrvSE`, about 1.9 cores, appearing only under load, likely polled by a hardware-monitoring app), plus Defender and System. It was steady across runs, so the comparisons are fair, but absolute req/s are probably lower than on a clean machine, since that CPU is not pinned away from the server cores.

Accuracy (`accuracy.csv`; Imagenette validation, 3,925 images, top-1 over all 1,000 classes; SST-2 validation, 872 sentences; each backend through the server's own preprocess and predict at batch 1 and 8):

| model | backend | top-1 batch 1 | top-1 batch 8 | answers differing from PyTorch (b1 / b8) | answers changed b1 -> b8 |
|---|---|---|---|---|---|
| resnet50 | torch | 87.18% | 87.18% | - | 0 |
| resnet50 | onnx (fp32) | 87.18% | 87.18% | 0 / 0 (max logit diff 0.0) | 0 |
| resnet50 | onnx-int8 (static) | 87.44% | 87.44% | 120 / 120 | 0 |
| distilbert | torch | 91.06% | 91.06% | - | 0 |
| distilbert | onnx (fp32) | 91.06% | 91.06% | 0 / 0 (max logit diff 0.0) | 0 |
| distilbert | onnx-int8 (dynamic) | 90.25% | 90.14% | 19 / 20 | 17 |

Swap test (`swap_control.csv`, `swap.csv`): batched ResNet-50 server starting on `torch`, the shipped limits (queue 64, queue timeout 2 s), cache off, 30 closed-loop users for 90 s (no warm-up; 30 users rather than 50 so that the no-swap load stays clear of the 2 s timeout), same cores as above, commit c362f0f. The swap run calls `POST /admin/models/resnet50/activate/{version}` every 15 s.

| run | swaps (time s: version, duration s) | swap status | requests | failed | req/s | p50 / p95 (ms) | max gap (s) |
|---|---|---|---|---|---|---|---|
| control (no swaps) | - | - | 2,540 | 0 | 28.3 | 1,100 / 1,200 | 2 |
| swap | 15.5: onnx-fp32, 0.49; 30.2: onnx-int8, 0.17; 45.8: torch, 0.79; 60.4: onnx-fp32, 0.41; 75.2: onnx-int8, 0.20 | all 200 | 6,737 | 0 | 75.0 | 220 / 1,100 | 1 |

Req/s and latency differ between the two runs because the swap run spent about two thirds of its 90 s on the faster ONNX versions (about 30 s each on torch, onnx-fp32 and onnx-int8), not because swapping speeds anything up. The control is there to show the load itself causes no failures, so a failure in the swap run could be blamed on a swap.

What this shows, and no more:
- On this laptop CPU, at 50 users, ONNX Runtime fp32 was about 1.8-2.0x PyTorch batched for ResNet-50 and about 1.1-1.3x for DistilBERT (ratios as in the table's last column), with identical answers on both test sets. INT8 was the big step: ResNet-50 static INT8 about 5x PyTorch (141.7 batched, 162.8 naive vs 27.9 PyTorch batched) with no measurable accuracy loss on Imagenette (87.44% vs 87.18%; 120 of 3,925 top-1 answers differ from PyTorch's for a net of about 10 more correct, so the +0.26 points is noise), and DistilBERT dynamic INT8 1.9x (batched) and 4.4x (naive) PyTorch batched, at a cost of about 0.8-0.9 accuracy points on SST-2.
- Batching did not help on CPU here except for DistilBERT on PyTorch (1.21x over naive). For every ONNX case and for ResNet-50 on PyTorch, 10 independent one-thread requests beat one batch of 8 on 10 threads, and the gap grows as the model gets faster: DistilBERT INT8 naive 621.9 vs batched 272.3 req/s (2.28x), with p95 98 vs 240 ms. Possible reasons, none tested: one call over 10 intra-op threads scales worse than 10 one-thread calls; DistilBERT batches pad every sentence to the longest one in the batch, so a batch does extra work that one-at-a-time does not; dynamic INT8 computes its activation scales per batch over the padded tensor. The batched DistilBERT INT8 runs also spread widely (258.5-306.2).
- The Phase 2 conclusion (batching 0.79x for ResNet-50, 1.25x for DistilBERT, `repeats_50users.csv`) was measured with spin-waiting on, in another session; with spinning off, PyTorch batched / naive is 0.93x for ResNet-50 and 1.21x for DistilBERT. Batching is still slower than the tuned naive server for ResNet-50, by less.
- Dynamic INT8 makes a DistilBERT answer depend on its batch-mates: 17 of 872 sentences changed label between batch 1 and batch 8. Static INT8 (fixed scales) and fp32 changed none.
- The ResNet INT8 calibration images (100, Imagenette training split) come from the same 10 classes as the test images, so the accuracy check may flatter static INT8; loss on general 1,000-class traffic was not measured.
- Five live swaps under load (fp32 -> INT8 -> PyTorch -> fp32 -> INT8), each 0.17-0.79 s from call to switch, with 0 failed requests out of 6,737. This is one run of each; it shows the swap does not drop requests at this load, not that it never can.
- All of this is one laptop CPU with 2.3-4.1 cores of background load; absolute numbers will differ elsewhere, and only 3 runs back each median.

Reproduce (laptop on AC, close other apps; `run_onnx.py` takes about 40 minutes per pass):
```
uv run python -m scripts.fetch_eval_data
uv run python -m scripts.export_onnx
uv run python -m scripts.check_accuracy
uv run python -m scripts.run_onnx
uv run python -m scripts.run_onnx --mode naive --out onnx_naive.csv
uv run python -m scripts.run_onnx --models resnet50 --backends onnx-int8 --repeats 1 --out onnx_rerun.csv
uv run python -m scripts.run_swap --control
uv run python -m scripts.run_swap
```

### ResNet-50 INT8 on all 1,000 classes (`accuracy_imagenetv2.csv`, Dec 20, 2026)

The Imagenette check above used 10 classes, the same 10 the INT8 calibration images came from. To test the claim more widely, the same three ResNet-50 versions ran on ImageNet-V2 matched-frequency: 10,000 images, 10 from each of the 1,000 ImageNet classes, none used for calibration (calibration was not redone). Batch 8 only: Phase 4 found no batch-1 vs batch-8 label changes for ResNet-50 on any backend.

| backend | top-1 | top-5 | agree with PyTorch (top-1) | max logit diff |
|---|---|---|---|---|
| torch (fp32) | 69.89% | 88.86% | - | - |
| onnx-fp32 | 69.89% | 88.86% | 100% (0 differ) | 0.0001 |
| onnx-int8 (static) | 69.53% | 88.78% | 92.82% (718 differ) | 4.57 |

What this shows, and no more:
- Static INT8 calibrated on 100 images from 10 classes costs 0.36 top-1 points (36 fewer correct of 10,000) and 0.08 top-5 points across all 1,000 classes. So "no measurable loss" holds on Imagenette's 10 classes; on the full class range the honest claim is "under 0.4 points". One run, one model; no significance test (per-image answers were not saved).
- INT8 changes the top-1 answer for 7.2% of images, mostly to another wrong answer or between close classes: the net accuracy change is far smaller than the number of changed answers.
- ONNX fp32 matches PyTorch exactly in top-1, as on Imagenette.
- The torch number (69.89%) is in line with ImageNet-V2 being harder than the original validation set for models trained on ImageNet; the 80.9% torchvision reports for these weights is on the original set, which is gated and was not used.

Run: `uv run python -m scripts.fetch_eval_data --imagenetv2` (1.26 GB download, an uncompressed tar despite its `.gz` name), then `uv run python -m scripts.check_accuracy --imagenetv2`.

## Background CPU before Phase 6

`scripts/probe_background.py`: no server; 30 s idle, then 10 busy-loop processes pinned to cores 0-9 for 60 s three ways (start/end snapshots only, as `run_onnx.py` does; plus a `psutil.process_iter()` sweep every 2 s; snapshots only again), CPU of all other processes in cores. Two runs, laptop on AC, Docker Desktop with no containers, Chrome and VS Code open.

| phase (other-process cores) | run 1 | run 2 |
|---|---|---|
| idle | 2.31 (WmiPrvSE 1.44) | 1.07 (WmiPrvSE 0.32) |
| load, snapshots only | 2.15 (WmiPrvSE 0.81) | 1.13 (WmiPrvSE 0.26) |
| load + 2 s process sweep | 1.46 (WmiPrvSE 0.54) | 1.67 (WmiPrvSE 0.34) |
| load, snapshots only (repeat) | 2.29 (WmiPrvSE 0.91) | 2.02 (WmiPrvSE 0.30; claude.exe 0.68) |

Findings:
- `WmiPrvSE` did not rise with a plain CPU load, and the 2 s sweep did not raise it above the snapshot-only phases (run 1: 1.44 idle vs 0.81-0.91 under load; run 2: 0.26-0.34 in every phase). So the harness's start/end snapshots, which the snapshot-only phases match, are not the cause. Two runs differing by 4x (idle 1.44 vs 0.32) and one run of each phase: this rules out a strong CPU-load or sweep effect, not a small one. Its CPU is bursty (0.3-1.4 cores in these runs).
- The WMI-Activity log (readable without admin) shows the callers: Dell agents (`Dell.TechHub.Diagnostics.SubAgent`), `SecurityHealthService` (Win32_DeviceGuard), `NVDisplay.Container`, and several now-exited clients running process-start event subscriptions and BitLocker volume queries every few seconds. The hot host process serves the Provider_DiagnosticsServices / PlatformBios (`wmiprov.dll`) providers; the one client behind each burst was not isolated (event log gives no CPU per client).
- Other steady users: `MsMpEng` (Defender) 0.1-0.25, VS Code 0.1-0.35, `svchost` 0.1-0.4, `System` 0.1-0.3, `MemCompression` up to 0.4, `XtuService` 0.05.
- So most of the 2.3-4.1 cores in Phase 4 is probably the machine's baseline plus bursts (the Phase 4 runs also had Locust, whose children are excluded). Idle total here is already 1.1-2.3 cores. Not tested: WmiPrvSE under a real inference server plus Locust (Phase 4 saw about 1.9 cores there; the busy loops reached 1.4 at most, and that was at idle), so a reaction to network or process-start activity is not ruled out. Phase 6 runs record `other_cpu_cores` and the top process, which will show it.

For benchmark runs: quit Chrome, VS Code and the Dell apps (TechHub, SupportAssist, Alienware Command Center) if possible; services stay on. Keep recording `other_cpu_cores`; compare runs only within the same session.

## Phase 6: the five experiments

Setup for every experiment: same machine as above, server on logical cores 0-9, Locust on 10-11, on AC, preflight once per experiment (AC, idle cores), `power_plugged` re-read for every run. One entry point, `scripts/run_experiments.py`, at commit 56e79c1 (the final Experiment 4 run at 826f26b, see its section). A fresh server per run, 30 s warm-up discarded, 60 s measured, closed loop (`wait_time = 0`) except Experiment 4, varied inputs, cache off, rate limit off, PyTorch backend unless Experiment 5, spin-waiting off (the server default since Phase 4). Defaults unless the experiment varies them: batched mode, `max_batch_size` 8, `max_wait_ms` 5, 10 torch threads, 1 batch worker, 50 users. **3 repeats per point**, repeats as the outer loop (every point runs once before any point runs twice), so a slow drift over the night hits every point alike. Tables give the **median of the 3 runs**; every run is in the CSVs.

The whole grid ran overnight from 2026-12-19 17:13 to 2026-12-20 00:35: 216 rows, 0 rows with an error, 0 retried (`attempts` is 1 in every row), largest gap in Locust's per-second history 2 s (the harness repeats a run over 3 s). Background CPU (`other_cpu_cores`, CPU of every process except the server and Locust, in cores; mostly `WmiPrvSE` and Defender) was 0.31-4.10 cores in exp1 (median 2.38), 0.38-3.24 in exp2 (1.10), 0.38-1.28 in exp3 (0.64), 1.99-3.35 in exp5 (2.26). Runs with more than 3 cores of background load are called noisy below: 23 of 120 in exp1, 2 of 30 in exp2, 0 of 36 in exp3, 2 of 18 in exp5. They are kept in the medians.

Reproduce one experiment (the harness refuses to overwrite a CSV, so move the published one first; needs at least 12 logical cores, since the core split is fixed):
```
uv run python scripts/make_loadtest_data.py
mv results/exp1_batching.csv results/exp1_batching.published.csv
uv run python -m scripts.run_experiments exp1          # or exp2 / exp3 / exp4 / exp5 / all
uv run python scripts/plot_results.py                  # results/plots/*.png
```

### Experiment 1: batching on vs off (`exp1_batching.csv`)

![Experiment 1: throughput vs users, naive vs batched](plots/exp1_throughput_vs_users.png)

Modes: **naive** = no batcher, each request its own model call on 1 torch thread, many in parallel (a plain `def` route in Starlette's thread pool; this is the "tuned naive" server of Phases 1-4, not a one-at-a-time server). **batched** = one batch worker using all 10 threads. **multi-N** = `FERRY_BATCH_WORKERS=N`, up to N batches per model at once, each on 10 / N threads. Users 1, 10, 50, 100, 200.

Median req/s (median p95 in ms):

| model | users | naive | batched | multi-2 | multi-5 |
|---|---|---|---|---|---|
| resnet50 | 1 | 10.29 (110) | 14.77 (92) | 16.94 (80) | 12.71 (93) |
| resnet50 | 10 | **36.39** (300) | 28.18 (370) | 29.53 (490) | 32.32 (670) |
| resnet50 | 50 | 30.24 (2,100) | 28.86 (2,000) | 31.06 (2,000) | 30.12 (2,200) |
| resnet50 | 100 | 30.32 (3,800) | 28.93 (3,600) | 30.47 (3,700) | 29.94 (3,800) |
| resnet50 | 200 | 30.32 (7,300) | 28.33 (7,200) | 30.30 (6,800) | 29.83 (6,900) |
| distilbert | 1 | 43.93 (32) | 32.43 (41) | 33.86 (39) | 31.60 (42) |
| distilbert | 10 | 125.33 (99) | 143.05 (88) | 148.74 (94) | 148.61 (120) |
| distilbert | 50 | 122.14 (490) | 147.61 (410) | 168.48 (370) | **197.88** (360) |
| distilbert | 100 | 120.83 (920) | 147.95 (760) | 166.56 (690) | 197.06 (630) |
| distilbert | 200 | 121.10 (1,800) | 145.96 (1,500) | 169.19 (1,300) | 197.19 (1,100) |

p99 at 200 users (ms): ResNet-50 naive 12,000, batched 7,200, multi-2 7,000, multi-5 7,100; DistilBERT naive 5,000, batched 1,500, multi-2 1,300, multi-5 1,200.

Result line: **Batching raised DistilBERT peak throughput from 125.3 (naive) to 148.0 req/s with one batch worker (1.18x) and to 197.9 req/s with 5 batch workers (1.58x). For ResNet-50 it did not: naive peaked at 36.4 req/s, batched at 28.9 (0.80x), multi-5 at 32.3.**

What this shows, and no more:
- DistilBERT: batching wins from 10 users up, and running several smaller batches in parallel wins more: at 50 users multi-5 (5 workers x 2 threads) gave 197.88 req/s, 1.34x one worker on 10 threads and 1.62x naive, with lower p95 (360 vs 410 vs 490 ms).
- ResNet-50: naive peaks at 10 users (36.39, all three runs 35.75-36.71), then settles at about 30.3 from 50 users up; batched stays at 28.2-28.9. At 50 users batched / naive is 0.95x, multi-2 / naive 1.03x (30.97-31.36 vs 30.05-30.60; every naive run there had more than 3 background cores). Splitting the 10 threads across workers recovers the batched shortfall and roughly matches naive from 50 users up (1.00-1.03x), but no batched mode comes near naive's 36.39 peak at 10 users.
- Batching does buy a shorter tail under heavy load: at 200 users ResNet-50 naive p99 was 12,000 ms against 7,200 batched, with p95 about the same; DistilBERT 5,000 vs 1,500. Why naive's p99 is so much worse than its p95 was not investigated.
- 1 user: there is nothing to batch, so this compares 10 threads on one request (batched) with 1 thread (naive). ResNet-50 is faster on 10 threads (14.77 vs 10.29), DistilBERT on 1 (43.93 vs 32.43). One DistilBERT batched 1-user run gave 50.13 req/s against 31.48-32.43 in the other two; that run had 0.31 cores of background load against 2.38-2.65. 1-user runs can move by about 50% between repeats (the fast outlier was the run with the least background load), so read that row loosely.
- Noisy runs: 23 of 120 rows had more than 3 background cores (3.06-4.10). They are all 9 ResNet naive runs at 50-200 users, 13 other ResNet runs at 50-200 users, and one DistilBERT batched run at 50 users. The ResNet naive spread stays small (30.05-30.60 at 50 users), but naive may be slightly understated there.
- Average batch at 10 users was 5.0 for one worker, 2.2-2.9 for multi-2 and 1.35-1.50 for multi-5: more workers means a free worker picks up whatever is waiting, so batches are smaller at light load. From 50 users up every batched mode forms batches of 7.4-8.0.

### Experiment 2: batch size (`exp2_batch_size.csv`)

![Experiment 2: throughput and p95 vs max batch size](plots/exp2_batch_size.png)

Batched, 1 worker, wait 5 ms, 50 users, `max_batch_size` 1, 4, 8, 16, 32. Median req/s (min-max), median p95 (ms), median average batch formed:

| max batch | resnet50 req/s | p95 | avg batch | distilbert req/s | p95 | avg batch |
|---|---|---|---|---|---|---|
| 1 | 20.72 (19.60-22.07) | 2,500 | 1.00 | 86.25 (74.94-86.87) | 610 | 1.00 |
| 4 | 28.43 (25.76-30.46) | 1,900 | 4.00 | 136.96 (117.32-137.46) | 420 | 4.00 |
| 8 | 28.06 (26.28-28.84) | 2,000 | 8.00 | 145.18 (127.91-148.28) | 420 | 7.99 |
| 16 | 26.11 (25.52-26.99) | 2,400 | 15.92 | 143.82 (143.23-154.21) | 450 | 15.96 |
| 32 | 25.03 (24.22-25.42) | 2,100 | 24.77 | 148.14 (137.88-151.77) | 370 | 24.96 |

Result line: **Batch size 4-8 gave the best ResNet-50 throughput (28.4 / 28.1 req/s) under a 2,000 ms p95 budget, and 8-32 the best DistilBERT throughput (144-148 req/s) with p95 at most 450 ms, at 50 users. Batch 1 was 27% (ResNet-50) and 42% (DistilBERT) below the best.**

What this shows, and no more:
- The clear finding is that batch 1 is worst for both models. Between 4 and 32 the medians differ by less than the run-to-run spread, so no single best size is claimed. ResNet-50 drifts down above 8 (26.11 at 16, 25.03 at 32).
- Batch 32 never fills at 50 users (average 24.6-25.0): with roughly one batch running and one forming, 50 users cannot fill two batches of 32.
- DistilBERT run 0 was slower than runs 1-2 at every batch size (for example 127.91 vs 145.18-148.28 at batch 8) and had more background load (1.05-2.22 cores vs 0.38-0.64). The medians come from runs 1-2 in practice. 2 noisy rows (ResNet batch 16 and 32, run 0, 3.06 and 3.24 cores).

### Experiment 3: max wait (`exp3_wait.csv`)

![Experiment 3: throughput vs p95 for each max wait](plots/exp3_wait.png)

Batched, 1 worker, batch 8, 50 users, `max_wait_ms` 0, 2, 5, 10, 20, 50. Median req/s (min-max), median p95 (ms):

| max wait (ms) | resnet50 req/s | p95 | distilbert req/s | p95 |
|---|---|---|---|---|
| 0 | 29.62 (29.41-29.75) | 1,900 | 147.65 (146.34-148.75) | 410 |
| 2 | 29.15 (28.49-29.35) | 2,000 | 149.29 (148.85-149.94) | 400 |
| 5 | 29.19 (28.42-29.97) | 2,000 | 149.18 (148.72-149.52) | 410 |
| 10 | 29.72 (29.29-29.91) | 1,900 | 147.34 (146.51-147.49) | 410 |
| 20 | 29.54 (29.37-29.57) | 1,900 | 148.26 (147.48-150.30) | 410 |
| 50 | 29.61 (29.08-29.62) | 1,900 | 147.77 (147.23-150.63) | 410 |

Result line: **Waiting 10 ms traded +0 ms p95 latency for +0.3% (ResNet-50) and -0.2% (DistilBERT) throughput against no wait at 50 users: no measurable effect.**

What this shows, and no more:
- At 50 closed-loop users the queue always held about 33 requests and every batch was full (average 7.97-8.00), so the batcher never had to wait: the size limit closed every batch before any wait timer could matter. This experiment cannot show the latency/throughput trade-off of waiting; that needs light load (a few users, or an open-loop rate below capacity), which was not run.
- This was the cleanest session of the night: background load 0.38-1.28 cores, no noisy rows, min-max spreads within 3% except ResNet-50 at wait 5 (28.42-29.97, 5%).

### Experiment 4: backpressure at 2x load (`exp4_backpressure.csv`)

![Experiment 4: non-200 answers and p99 over time, limits on vs off](plots/exp4_backpressure.png)

Setup: open loop (`ResnetOpenUser` / `DistilbertOpenUser`, one request per user every 5 s) at 2x the Experiment 1 batched peak: 57.8 req/s for ResNet-50 (289 users) and 296 req/s for DistilBERT (1,480 users). Each user waits a random 0-5 s before its first request and then restarts Locust's pacing clock, so arrivals are spread over time (commits 3c602af and 826f26b; see "How Experiment 4 was fixed" below). Limits on = the defaults, queue 64 for both models and queue timeout 2 s (not the ResNet-50 queue of 24 from Phase 3); limits off = queue 100,000, timeout 600 s. 3 repeats, server and load generator at commit 826f26b, run on 2026-12-20 from 17:32. All 12 rows: `attempts` 1, largest gap in Locust's history 2 s or less, on AC.

Background load was higher than in the earlier day run: `other_cpu_cores` 1.57-2.74 in 10 of 12 rows and 0.77 in the other two (one of them is the first row, ResNet-50 limits on). That is under the 3-core "noisy" mark used for every other experiment, and it hit limits on and off alike, but absolute rates are lower than in the earlier runs (limits-off DistilBERT served 114.45 req/s here vs 128.47 in the 15:59 run). Compare limits on with limits off within this table only.

Reading the CSV: `req_per_s` counts every answer including 429s (it is the arrival rate as answered), and `failures` counts only 504s (429 is not a Locust failure). The table gives served 200s per second (`n_200` / 60 s) and the 429 and 504 counts separately. Median of 3 runs (min-max):

| model | limits | arrival req/s (target) | 200s per s | 429 | 504 | p50 / p99 of 200s (ms) |
|---|---|---|---|---|---|---|
| resnet50 | on | 54.53 (54.49-54.60) of 57.8 | 25.85 (25.33-28.43) | 1,208 (1,172-1,211) | 492 (376-514) | 2,100 / 2,300 |
| resnet50 | off | 24.11 (23.73-24.46) | 23.85 (23.45-24.25) | 0 | 0 | 10,000 / 11,000 (10,972-11,000) |
| distilbert | on | 283.53 (283.38-284.40) of 296 | 118.93 (117.17-119.72) | 9,808 (9,801-9,954) | 0 | 630 (620-640) / 940 (880-990) |
| distilbert | off | 114.96 (112.61-118.78) | 114.45 (112.27-118.50) | 0 | 0 | 11,000 / 11,674 (11,000-12,000) |

In all 12 runs: 0 other 5xx, 0 connection errors, server alive at the end.

Result line: **At 2x load with limits on, the server stayed up in all 12 runs (0 crashes, 0 5xx other than 504, 0 connection errors) and kept the p99 of served requests at 0.88-0.99 s (DistilBERT) and 2.3 s (ResNet-50), against 11-12 s and 11 s with limits off, where nothing was rejected but every request waited; it served no fewer requests doing so (DistilBERT 118.93 vs 114.45 req/s, ResNet-50 25.85 vs 23.85).**

What this shows, and no more:
- Limits off never reached 2x. Once replies take longer than the 5 s send period, each user sends its next request as soon as the last one returns, so the load turns closed loop at about the server's capacity (arrival about equal to the served rate). Those rows show what an unbounded queue costs in latency (p50 10-11 s), not what happens at 2x arrivals.
- Limits on got 94-96% of the target arrival rate (54.49-54.60 of 57.8, 283.38-284.40 of 296), not 100%: users start over a 5 s spawn ramp and then wait 0-5 s, all inside the 60 s window. The table reports the measured arrival. The first 10 s window of the timeline shows the ramp (fewer 429s).
- DistilBERT, limits on: 57.7-58.6% of requests got 429, 0 got 504, and it served at least as much as limits off (median 118.93 vs 114.45; the ranges 117.17-119.72 and 112.27-118.50 overlap, so "about the same" is the safe reading). Backpressure here buys a sub-second tail at no throughput cost.
- ResNet-50, limits on: 36.0-37.3% got 429 and 11.6-15.9% got 504 (376-514 per run). With arrivals spread out the 64-slot queue stays full (average queue length 53-54 in the CSV), and 64 is deeper than ResNet-50 drains in 2 s at about 26 req/s (26 x 2 - 16 for the running and collecting batches leaves room for about 36), so requests at the back time out instead of being turned away. Phase 3 showed that `FERRY_MAX_QUEUE_SIZE_RESNET50=24` turns those 504s into 429s (0 504s in two runs; see the Phase 3 re-run above, measured under the burst artifact); this run used 64 and does not test 24. The 504 share is higher than in the 15:59 run (8.0-8.7%); a likely reason, not tested: that run's arrivals still bunched (see below), so the queue emptied between bunches.
- ResNet-50 limits on served about 8% more than limits off (25.85 vs 23.85; the ranges do not overlap). Why is not investigated.
- The timeline plot shows both effects are steady after the ramp: with limits on, 429s and p99 stay flat from the 20 s window; with limits off, p99 sits at 10-12 s from the first window. Most runs have 5 timeline windows (10-50 s) and one has 6, so most lines stop at 50 s; not investigated.

#### How Experiment 4 was fixed

Experiment 4 was run three times. Only the third run is a result; the first two are kept as the record of what went wrong.

| run | when, commit | what the load really was | DistilBERT limits on vs off, 200s per s (medians of 3) | CSVs |
|---|---|---|---|---|
| 1 | overnight Dec 19-20, 56e79c1 | one burst per second | 81.90 vs 110.00 | `exp4_burst_artifact/` |
| 2 | Dec 20 15:59, ae10717 | first request spread, later ones bunched again | 96.70 vs 128.47 | `exp4_partial_fix/` |
| 3 | Dec 20 17:32, 826f26b | spread out (checked with send times) | 118.93 vs 114.45 | this table |

Rates from different sessions are not comparable (the machine's background load and speed changed); the comparison that matters is limits on vs off within each run.

Step 1: bursts (run 1). Locust 2.48 dispatches `floor(spawn_rate)` users at once on each 1 s tick (`locust/dispatch.py`, lines 212-214), and `constant_throughput(0.2)` keeps each user's phase from then on. So users spawned on the same tick fired together forever, and the "steady 296 req/s" arrived as one burst of about 296 requests per second. With limits on, the server admitted about 80 per burst (the queue of 64 plus the batch being collected and the batch running), answered the rest 429, drained the admitted requests and then had nothing to do until the next burst. Limits off kept every request in the unbounded queue, so it was never idle and served more. Fix 3c602af: `OpenUser.on_start` sleeps `random.uniform(0, 5)` s before the first request. A same-session check (DistilBERT, 2x, one run each; ledger, and `results/raw/diag_2026-12-20/exp4_diag.jsonl` / `exp4_diag_jitter.jsonl`) raised limits on from 82.3 to 102.8 served req/s.

Step 2: the fix only spread the first request (run 2). Run 2 still had limits on below limits off (96.70 vs 128.47), and a diagnostic at 16:20 (`results/raw/diag_2026-12-20/exp4_diag_night.jsonl`, DistilBERT, limits on, 150 req/s, only about 17% above what limits off served) still shed 45-46% of requests (4,139 and 4,044 of 9,000) while serving 81.0 and 82.6 req/s on 2.0-2.1 server cores; the server's own `/metrics` counts matched Locust's exactly. To see why, I recorded both ends on the same clock (`time.perf_counter`, which is system-wide on Windows): `scripts/diagnostics/diagapp.py` wraps the app and logs the server-side arrival time and status of every `/predict` plus, every ~5 ms, the queue length, batches in flight and event-loop lag; `scripts/diagnostics/clientlog_locustfile.py` logs Locust's send times. At 150 req/s, before the second fix (numbers from the analysis recorded in the ledger and in commit 826f26b's message; the client log of this run was later overwritten, the server-side dump survives as `results/raw/diag_2026-12-20/shed_dump.json`, git-ignored):
- Client send times were as bursty as server arrivals: variance/mean of requests per 100 ms about 100 (1 for evenly random arrivals), a near-silence of 0.5-0.9 s every second, and 85% of sends in the first 0.1 s of each second. So the bunching came from the client, not from the server's event loop.
- The batcher sat idle with an empty queue 19% of the time; 79-83 req/s were served and 45-47% got 429, with the server on 2.0-2.1 cores.

The cause: `constant_throughput` paces from `_cp_last_run`, which Locust sets when the user is created (`locust/user/users.py`, line 151). The first wait after the random sleep therefore subtracted that sleep, and every user fell back into its spawn cohort after one request. Fix 826f26b: reset `self._cp_last_run` at the end of `on_start`. Same setup after the fix (`shed2_dump.json`, `shed2_sent.json`, after the first 10 s of ramp; ledger and commit message): variance/mean 1.0 at the client and 1.3 at the server, the batcher never idle with an empty queue, 133 req/s served and 11% 429.

A final check after the fix (`results/raw/diag_2026-12-20/exp4_diag_fixed.jsonl`, `scripts/diagnostics/exp4_diag_fixed.py`, DistilBERT, limits on): at a 150 req/s target (measured arrival 143.45 and 143.74) it served 131.5 and 125.6 req/s with 691 and 1,032 429s on about 4.0-4.2 server cores; at the 296 target (arrival 283.93) it served 122.1. So the "limits on sheds below capacity" question from run 2 is answered: it was the load generator, not the server.

The lesson for the method: run 2 looked like a fix because the headline number moved in the right direction (81.9 -> 96.70). Only a direct measurement of what the client sent showed the arrivals were still bunched.

### Experiment 5: PyTorch vs ONNX Runtime vs INT8 (`exp5_backends.csv`)

![Experiment 5: latency by backend](plots/exp5_backends.png)

Batched, 1 worker, batch 8, wait 5 ms, 10 threads, 50 users; backend order rotated each repeat. Accuracy from `accuracy.csv` (Phase 4: Imagenette validation 3,925 images, SST-2 validation 872 sentences).

| model | backend | req/s median (min-max) | p50 / p95 / p99 (ms) | req/s vs torch | top-1 |
|---|---|---|---|---|---|
| resnet50 | torch | 26.23 (26.10-26.48) | 1,800 / 2,200 / 2,300 | 1.00x | 87.18% |
| resnet50 | onnx (fp32) | 54.28 (53.77-54.42) | 880 / 1,000 / 1,100 | 2.07x | 87.18% |
| resnet50 | onnx-int8 (static) | 146.44 (146.31-146.57) | 330 / 390 / 430 | 5.58x | 87.44% |
| distilbert | torch | 129.28 (128.61-137.53) | 380 / 490 / 550 | 1.00x | 91.06% |
| distilbert | onnx (fp32) | 152.07 (144.75-153.43) | 330 / 400 / 440 | 1.18x | 91.06% |
| distilbert | onnx-int8 (dynamic) | 272.66 (269.94-274.17) | 180 / 220 / 280 | 2.11x | 90.25% (batch 1) / 90.14% (batch 8) |

Result line: **INT8 cut p95 latency by 82% for ResNet-50 (2,200 -> 390 ms) with no measurable accuracy loss (+0.26 points top-1, noise), and by 55% for DistilBERT (490 -> 220 ms) at a 0.81-0.92 point accuracy loss, at 50 closed-loop users.** Against the faster PyTorch runs of Experiment 3 (same settings, p95 2,000 and 410 ms) the cuts are 80% and 46%; see the third bullet.

What this shows, and no more:
- In a closed loop with a fixed 50 users, latency is about users / throughput (Little's law), so these latency cuts are the throughput gains seen from the user's side, not the time of one forward pass.
- The ONNX and INT8 numbers repeat Phase 4 within 0-6% (ResNet onnx 54.28 vs 51.0, int8 146.44 vs 141.7; DistilBERT onnx 152.07 vs 152.8, int8 272.66 vs 272.3).
- The PyTorch rows are lower than the same settings elsewhere that night (DistilBERT 129.28 here vs 145-149 in exp1-3; ResNet 26.23 vs 28-29.7), so the "vs torch" ratios here are probably on the high side. Against exp3's identical wait-5 point (29.19 and 149.18 req/s), ResNet-50 INT8 is 5.02x and DistilBERT INT8 1.83x. Every exp5 run had 1.99-3.35 background cores; the 2 noisy rows are both ResNet torch (3.03 and 3.35).
- Accuracy caveats: ResNet INT8 was calibrated on 10 Imagenette classes; on ImageNet-V2 (all 1,000 classes) it loses 0.36 top-1 points (see "ResNet-50 INT8 on all 1,000 classes" in the Phase 4 section). Dynamic INT8 changes 17 of 872 DistilBERT labels between batch 1 and batch 8.

### How the Phase 2 and Phase 4 conclusions changed

- **Naive baselines re-recorded** (Phase 4 open question): Experiment 1's naive runs have spin-waiting off and 3 repeats. At 50 users: ResNet-50 30.24 req/s (Phase 4: 29.9), DistilBERT 122.14 (Phase 4: 118.2). The Phase 1 single-run tuned-naive values (18.9 and 80.9) are confirmed wrong.
- **Batched vs naive, one worker, 50 users:** ResNet-50 0.95x (Phase 4: 0.93x; Phase 2 with spinning on: 0.79x), DistilBERT 1.21x (Phase 4: 1.21x). The Phase 4 conclusion holds: on this CPU one batch on 10 threads does not beat ten 1-thread requests for ResNet-50, and gains about 20% for DistilBERT.
- **Several smaller batches in parallel** (the Phase 4 hypothesis "one call over 10 threads scales worse than several smaller calls"): supported for DistilBERT, where 5 workers x 2 threads gave 1.34x one worker. For ResNet-50, 2 workers gave 1.08x one worker, which closes the gap to naive but does not pass it. The padding hypothesis for DistilBERT was not tested.
- **Batch size and wait:** at 50 users, any batch size from 4 up is about equally good and the wait setting does not matter, because batches fill instantly. The Phase 2 settings probe (batch 4 or 16 no better than 8) is consistent with this.
- **Overload (Phase 3):** see the correction note under "Phase 3 overload"; the Phase 3 limits-on throughput numbers carry the same burst artifact as the first Experiment 4 run. With arrivals spread out (Experiment 4, run 3), limits on served as much as limits off.

### Tunnel smoke test (`tunnel_smoke.csv`; not a benchmark)

The public profile (Cloudflare quick tunnel -> Caddy path filter -> api) checked from the laptop on 2026-12-20. Through the tunnel: `/health` 200, `/predict/distilbert` 200; `/metrics`, `/admin/models`, `/docs` and `/openapi.json` 404 (path filter); a request carrying its own `CF-Connecting-IP` got 403 from Cloudflare. Rate limit at 30 per minute: 70 parallel predicts gave 13 x 200 and 57 x 429 with `Retry-After: 60` (probably because the window already held earlier requests: an earlier run of 41 sequential requests in the same session got no 429, likely because it straddled a minute boundary, and the window is a calendar minute). Locust, 5 users, 30 s, rate limit raised to 100,000 for the run: 897 requests, 0 failures; DistilBERT p50 110 ms / p99 400 ms, ResNet-50 p50 250 ms / p99 790 ms. These latencies include the internet round trip through Cloudflare, so they say the public path works, not how fast the server is.
