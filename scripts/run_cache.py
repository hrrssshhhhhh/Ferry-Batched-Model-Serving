"""Phase 3 cache benchmark against a real Redis: the batched server with the cache off and on, same workload
(CacheUser: 25% of requests repeat an earlier input). Alternates off, on per repeat; each run starts a fresh
server, flushes Redis, warms up 30 s (discarded), measures 60 s.

Needs Redis on 127.0.0.1:6379 in a container named ferry-redis:
  docker run -d --name ferry-redis -p 127.0.0.1:6379:6379 redis:7-alpine
Usage: uv run python -m scripts.run_cache [--models distilbert,resnet50] [--users 10] [--repeats 3]
         [--server-cores 0-9] [--locust-cores 10-11] [--out cache.csv]
Same preflight as run_baseline.py.
"""
import csv
import os
import subprocess
import sys

import psutil

from scripts.run_baseline import RAW, ROOT, WARMUP_S, MEASURE_S, locust, machine, parse_cores, preflight, start_server
from scripts.run_overload import docker_cpu_s

REPEAT_RATE = 0.25  # recorded only; the workload uses REPEAT_RATE in loadtest/locustfile.py (importing it would load gevent)
USER_CLASS = {"resnet50": "ResnetCacheUser", "distilbert": "DistilbertCacheUser"}
FIELDS = ["model", "cache", "run", "users", "repeat_rate", "req_per_s", "n_total", "n_hits", "hit_ratio",
          "p50_ms", "p95_ms", "p99_ms", "hit_p50_ms", "hit_p95_ms", "miss_p50_ms", "miss_p95_ms", "failures",
          "docker_cpu_pct", "torch_threads", "server_cores", "locust_cores", "cpu_model", "logical_cores", "ram_gb",
          "commit", "power_plugged", "max_batch_size", "max_wait_ms"]


def parse(path) -> dict:
    """Aggregated row for all requests; "<path> [hit]" row for hits; plain "<path>" row for misses."""
    out = {"n_hits": 0, "hit_p50_ms": "", "hit_p95_ms": "", "miss_p50_ms": "", "miss_p95_ms": ""}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["Name"] == "Aggregated":
                out |= {"req_per_s": round(float(r["Requests/s"]), 2), "n_total": int(r["Request Count"]),
                        "p50_ms": float(r["50%"]), "p95_ms": float(r["95%"]), "p99_ms": float(r["99%"]),
                        "failures": int(r["Failure Count"])}
            elif r["Name"].endswith(" [hit]"):
                out |= {"n_hits": int(r["Request Count"]), "hit_p50_ms": float(r["50%"]), "hit_p95_ms": float(r["95%"])}
            else:
                out |= {"miss_p50_ms": float(r["50%"]), "miss_p95_ms": float(r["95%"])}
    out["hit_ratio"] = round(out["n_hits"] / out["n_total"], 3)
    return out


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    n = os.cpu_count()
    server_cores, locust_cores = parse_cores(arg("--server-cores", "0-9")), parse_cores(arg("--locust-cores", "10-11"))
    models, users, repeats = arg("--models", "distilbert,resnet50").split(","), int(arg("--users", "10")), int(arg("--repeats", "3"))
    subprocess.run(["docker", "exec", "ferry-redis", "redis-cli", "PING"], check=True)  # fail now, not as silent misses
    plugged = preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / arg("--out", "cache.csv")
    rows = []
    for model in models:
        for run in range(repeats):
            for cache in ("off", "on"):
                os.environ["FERRY_CACHE"] = "1" if cache == "on" else "0"  # start_server passes os.environ on
                subprocess.run(["docker", "exec", "ferry-redis", "redis-cli", "FLUSHALL"], check=True, capture_output=True)
                server, health = start_server(server_cores, False, len(server_cores), "batched")
                try:
                    assert health["cache"] == (cache == "on"), health
                    tag = f"cache_{model}_{cache}_{run}"
                    locust(USER_CLASS[model], users, WARMUP_S, RAW / f"warmup_{tag}", locust_cores)
                    vm0 = docker_cpu_s()
                    locust(USER_CLASS[model], users, MEASURE_S, RAW / tag, locust_cores)
                    rows.append({"model": model, "cache": cache, "run": run, "users": users, "repeat_rate": REPEAT_RATE,
                                 **parse(RAW / f"{tag}_stats.csv"),
                                 "docker_cpu_pct": round((docker_cpu_s() - vm0) / MEASURE_S * 100),
                                 "torch_threads": health["torch_threads"], "server_cores": server_cores,
                                 "locust_cores": locust_cores, **machine(), "power_plugged": plugged,
                                 "max_batch_size": health["max_batch_size"], "max_wait_ms": health["max_wait_ms"]})
                    print(rows[-1], flush=True)
                    assert cache == "off" or rows[-1]["n_hits"], "cache on but 0 hits: server cannot reach Redis?"
                finally:
                    psutil.Process().cpu_affinity(list(range(n)))
                    for p in psutil.Process(server.pid).children(recursive=True):
                        p.kill()
                    server.kill()
                    server.wait()
                with open(out, "w", newline="") as f:  # rewrite after every run so a crash keeps what was measured
                    w = csv.DictWriter(f, FIELDS)
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    main()
