"""Phase 4 swap test: hot-swap ResNet-50 versions during a Locust run and check that no request fails.

Starts a batched server (FERRY_BACKEND=torch, cache off, Phase 1-2 queue settings from start_server) with a random
admin token generated here (never printed), runs Locust ResnetUser with 50 users for 90 s, and every 15 s activates
the next version in the cycle torch -> onnx-fp32 -> onnx-int8 -> torch -> ... Each swap's HTTP status and duration
(load + switch) is recorded. Writes results/swap.csv: one row per swap, with the run's totals (requests, failures,
throughput, percentiles) repeated on every row. Exits non-zero if any request failed or any swap returned non-200.

Needs models/resnet50/onnx-fp32 and onnx-int8 from scripts.export_onnx.
Usage: uv run python -m scripts.run_swap [--users 50] [--seconds 90] [--every 15] [--server-cores 0-9] [--locust-cores 10-11]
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
from scripts.run_baseline import RAW, ROOT, URL, locust, machine, parse_cores, parse_stats, preflight, start_server

CYCLE = ("onnx-fp32", "onnx-int8", "torch")  # the server starts on torch
FIELDS = ["t_s", "version", "status", "duration_s", "requests", "failures", "req_per_s", "p50_ms", "p95_ms", "p99_ms",
          "users", "seconds", "server_cores", "locust_cores", "commit"]


def activate(token: str, version: str) -> tuple[int, float]:
    req = urllib.request.Request(f"{URL}/admin/models/resnet50/activate/{version}", method="POST",
                                 headers={"Authorization": f"Bearer {token}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
    return status, time.perf_counter() - t0


def request_count(path) -> int:
    with open(path, newline="") as f:
        return int(next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")["Request Count"])


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    n = os.cpu_count()
    server_cores, locust_cores = parse_cores(arg("--server-cores", "0-9")), parse_cores(arg("--locust-cores", "10-11"))
    users, seconds, every = int(arg("--users", "50")), int(arg("--seconds", "90")), float(arg("--every", "15"))
    missing = set(CYCLE) - set(versions("resnet50"))
    if missing:
        raise SystemExit(f"resnet50 versions missing: {sorted(missing)}; run `uv run python -m scripts.export_onnx`")
    token = secrets.token_urlsafe(32)
    os.environ.update(FERRY_BACKEND="torch", FERRY_ADMIN_TOKEN=token)  # start_server passes os.environ on
    os.environ.pop("FERRY_CACHE", None)
    preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    swaps = []
    server, health = start_server(server_cores, False, len(server_cores), "batched")
    try:
        assert health["versions"]["resnet50"] == "torch" and health["mode"] == "batched" and health["cache"] is False, health
        # locust() pins this process (and so Locust) to the Locust cores; the swap calls below are cheap HTTP calls.
        load = threading.Thread(target=locust, args=("ResnetUser", users, seconds, RAW / "swap", locust_cores),
                                kwargs={"check": False})  # Locust exits 1 on any failure; the stats CSV is checked below
        t0 = time.perf_counter()
        load.start()
        for i, version in zip(itertools.count(1), itertools.cycle(CYCLE)):
            if i * every >= seconds - 5:  # leave the last swap a few seconds of traffic
                break
            time.sleep(max(0.0, t0 + i * every - time.perf_counter()))
            status, duration = activate(token, version)
            swaps.append({"t_s": round(time.perf_counter() - t0, 1), "version": version, "status": status,
                          "duration_s": round(duration, 2)})
            print(swaps[-1], flush=True)
        load.join()
    finally:
        psutil.Process().cpu_affinity(list(range(n)))
        for p in psutil.Process(server.pid).children(recursive=True):
            p.kill()
        server.kill()
        server.wait()
    stats = RAW / "swap_stats.csv"
    totals = {"requests": request_count(stats), **parse_stats(stats), "users": users, "seconds": seconds,
              "server_cores": server_cores, "locust_cores": locust_cores, "commit": machine()["commit"]}
    with open(ROOT / "results" / "swap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows({**s, **totals} for s in swaps)
    bad = [s for s in swaps if s["status"] != 200]
    print(f"{totals['requests']} requests, {totals['failures']} failed; {len(swaps)} swaps, {len(bad)} not 200", flush=True)
    sys.exit(1 if totals["failures"] or bad or not swaps else 0)


if __name__ == "__main__":
    main()
