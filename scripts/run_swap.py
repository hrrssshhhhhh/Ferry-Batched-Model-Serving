"""Phase 4 swap test: hot-swap ResNet-50 versions during a Locust run and check that no request fails.

Starts a batched server (FERRY_BACKEND=torch, cache off) with the queue limits the server ships with (queue 64,
2 s queue timeout) and a random admin token generated here (never printed), runs Locust ResnetUser with 30 users
for 90 s, and every 15 s activates the next version in the cycle torch -> onnx-fp32 -> onnx-int8 -> torch -> ...
Each swap's HTTP status (0 if the call itself failed, with the error text) and duration (load + switch) is recorded.
Writes results/swap.csv: one row per swap, with the run's totals (requests, failures, throughput, percentiles)
repeated on every row. Swapping stops at the first swap that is not 200.

--control runs the same load with no swaps and writes results/swap_control.csv (one totals row). Run --control
first, then the swap run: both must show 0 failed requests. A control with failures means the load itself is too
much for the 2 s timeout (lower --users), so failures in the swap run could not be blamed on the swaps.
Exits non-zero if any request failed, Locust made no requests, or any swap was not 200 (or none ran), or if the
machine froze (max_gap_s: a gap over 3 s in Locust's per-second stats history); a frozen run is invalid, rerun it.

Needs models/resnet50/onnx-fp32 and onnx-int8 from scripts.export_onnx.
Usage: uv run python -m scripts.run_swap [--control] [--users 30] [--seconds 90] [--every 15] [--server-cores 0-9] [--locust-cores 10-11]
Same preflight as run_baseline.py.
"""
import csv
import itertools
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request

import psutil

from app.models.registry import versions
from scripts.run_baseline import RAW, ROOT, URL, locust, machine, max_gap_s, parse_cores, parse_stats, preflight, start_server

CYCLE = ("onnx-fp32", "onnx-int8", "torch")  # the server starts on torch
FIELDS = ["t_s", "version", "status", "duration_s", "error", "requests", "failures", "req_per_s", "p50_ms", "p95_ms",
          "p99_ms", "users", "seconds", "server_cores", "locust_cores", "commit", "max_gap_s"]


def activate(token: str, version: str) -> tuple[int, float, str]:
    """(HTTP status, seconds, error text); status 0 when no HTTP answer came (connection error, timeout)."""
    req = urllib.request.Request(f"{URL}/admin/models/resnet50/activate/{version}", method="POST",
                                 headers={"Authorization": f"Bearer {token}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            status, error = r.status, ""
    except urllib.error.HTTPError as e:
        status, error = e.code, e.read().decode(errors="replace")
    except OSError as e:  # URLError, socket timeout, connection reset
        status, error = 0, repr(e)
    return status, time.perf_counter() - t0, error


def request_count(path) -> int:
    with open(path, newline="") as f:
        return int(next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")["Request Count"])


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    n = os.cpu_count()
    control = "--control" in sys.argv
    name = "swap_control" if control else "swap"
    server_cores, locust_cores = parse_cores(arg("--server-cores", "0-9")), parse_cores(arg("--locust-cores", "10-11"))
    # 30, not 50: at ~27 req/s, 50 closed-loop users would queue ~1.9 s even without swaps, on the edge of the timeout
    users, seconds, every = int(arg("--users", "30")), int(arg("--seconds", "90")), float(arg("--every", "15"))
    missing = set(CYCLE) - set(versions("resnet50"))
    if missing:
        raise SystemExit(f"resnet50 versions missing: {sorted(missing)}; run `uv run python -m scripts.export_onnx`")
    token = secrets.token_urlsafe(32)
    os.environ.update(FERRY_BACKEND="torch", FERRY_ADMIN_TOKEN=token)  # start_server passes os.environ on
    for k in ("FERRY_CACHE", "FERRY_MAX_QUEUE_SIZE_RESNET50"):  # test the shipped defaults, no per-model override
        os.environ.pop(k, None)
    preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    stats = RAW / f"{name}_stats.csv"
    stats.unlink(missing_ok=True)  # a stale file from an earlier run must not pass for this one
    swaps = []
    server, health = start_server(server_cores, False, len(server_cores), "batched", max_queue=64, queue_timeout_ms=2000)
    try:
        assert health["versions"]["resnet50"] == "torch" and health["mode"] == "batched" and health["cache"] is False, health
        assert health["queue_timeout_ms"] == 2000 and health["max_queue_size"] == 64, health
        assert health["max_queue_sizes"]["resnet50"] == 64, health
        # locust() pins this process (and so Locust) to the Locust cores; the swap calls below are cheap HTTP calls.
        load = threading.Thread(target=locust, args=("ResnetUser", users, seconds, RAW / name, locust_cores),
                                kwargs={"check": False}, daemon=True)  # Locust exits 1 on any failure; stats checked below
        t0 = time.perf_counter()
        load.start()
        for i, version in zip(itertools.count(1), itertools.cycle(CYCLE)):
            if control or i * every >= seconds - 5:  # leave the last swap a few seconds of traffic
                break
            time.sleep(max(0.0, t0 + i * every - time.perf_counter()))
            status, duration, error = activate(token, version)
            swaps.append({"t_s": round(time.perf_counter() - t0, 1), "version": version, "status": status,
                          "duration_s": round(duration, 2), "error": error})
            print(swaps[-1], flush=True)
            if status != 200:
                break
        load.join()
    finally:
        psutil.Process().cpu_affinity(list(range(n)))
        for p in psutil.Process(server.pid).children(recursive=True):
            p.kill()
        server.kill()
        server.wait()
    if not stats.exists():
        raise SystemExit("Locust wrote no stats: it did not run")
    totals = {"requests": request_count(stats), **parse_stats(stats), "users": users, "seconds": seconds,
              "server_cores": server_cores, "locust_cores": locust_cores, "commit": machine()["commit"],
              "max_gap_s": max_gap_s(RAW / f"{name}_stats_history.csv")}
    with open(ROOT / "results" / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows([{**s, **totals} for s in swaps] if not control else [totals])
    bad = [s for s in swaps if s["status"] != 200]
    print(f"{totals['requests']} requests, {totals['failures']} failed; {len(swaps)} swaps, {len(bad)} not 200", flush=True)
    if totals["max_gap_s"] > 3:  # a frozen machine shows up as timeouts and failed swaps, so no verdict at all
        raise SystemExit(f"machine froze for {totals['max_gap_s']} s during the run (no Locust stats): invalid, rerun")
    sys.exit(1 if not totals["requests"] or totals["failures"] or bad or (not control and not swaps) else 0)


if __name__ == "__main__":
    main()
