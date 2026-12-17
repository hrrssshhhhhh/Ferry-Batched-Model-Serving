"""Phase 3 overload benchmark: open-loop load at a fixed arrival rate against the batched server, with the
queue limits on (real defaults) or effectively off. Each run starts a fresh server, warms up 30 s (discarded),
measures 60 s, then checks the server is still alive and /health answers.

Usage: uv run python -m scripts.run_overload [--models distilbert,resnet50] [--users distilbert=1400,resnet50=225]
         [--limits on,off,on] [--server-cores 0-9] [--locust-cores 10-11]
         [--limit-concurrency 4096] [--keep-alive 30] [--out overload.csv]
Per-model queue bound: set FERRY_MAX_QUEUE_SIZE_<MODEL> (e.g. FERRY_MAX_QUEUE_SIZE_RESNET50=24) in the environment;
it overrides both limit modes, so use it only with --limits on. The max_queue column is read back from /health.
Arrival rate = users / 5 (OpenUser sends one request per user every 5 s). Same preflight as run_baseline.py.
"""
import csv
import json
import os
import re
import sys
import urllib.request

import psutil

from scripts.run_baseline import RAW, ROOT, URL, WARMUP_S, MEASURE_S, locust, machine, parse_cores, preflight, start_server

USER_CLASS = {"resnet50": "ResnetOpenUser", "distilbert": "DistilbertOpenUser"}
LIMITS = {"on": (64, 2000), "off": (100000, 600000)}  # (FERRY_MAX_QUEUE_SIZE, FERRY_QUEUE_TIMEOUT_MS)
FIELDS = ["model", "limits", "max_queue", "queue_timeout_ms", "users", "target_req_per_s", "req_per_s", "n_total",
          "n_200", "n_429", "n_504", "n_5xx_other", "n_conn_err", "n_other", "p50_200_ms", "p95_200_ms", "p99_200_ms",
          "server_alive", "health_ok", "server_rss_mb", "limit_concurrency", "keep_alive_s", "docker_cpu_pct",
          "torch_threads", "server_cores", "locust_cores", "cpu_model", "logical_cores", "ram_gb", "commit",
          "power_plugged", "max_batch_size", "max_wait_ms"]


def parse_status(path) -> dict:
    """Per-status counts from an OpenUser *_stats.csv: the plain "<path>" row is 200s, "<path> [NNN]" rows are
    everything else ([0] = connection error). Percentiles come from the 200 row only."""
    out = {"n_200": 0, "n_429": 0, "n_504": 0, "n_5xx_other": 0, "n_conn_err": 0, "n_other": 0,
           "p50_200_ms": "", "p95_200_ms": "", "p99_200_ms": ""}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["Name"] == "Aggregated":
                out["req_per_s"], out["n_total"] = round(float(r["Requests/s"]), 2), int(r["Request Count"])
                continue
            n, m = int(r["Request Count"]), re.search(r" \[(\d+)\]$", r["Name"])
            code = int(m.group(1)) if m else 200
            key = {200: "n_200", 429: "n_429", 504: "n_504", 0: "n_conn_err"}.get(
                code, "n_5xx_other" if code >= 500 else "n_other")
            out[key] += n
            if code == 200 and n:
                out |= {"p50_200_ms": float(r["50%"]), "p95_200_ms": float(r["95%"]), "p99_200_ms": float(r["99%"])}
    return out



def docker_cpu_s() -> float:
    """CPU seconds used so far by visible Docker Desktop / VM processes, which are not pinned away from the benchmark
    cores. A VM worker hidden from a non-admin user (vmmem/vmwp) is not counted."""
    total = 0.0
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower().startswith(("docker", "com.docker", "vmmem", "vmwp")):
            try:
                t = p.cpu_times()
                total += t.user + t.system
            except psutil.Error:
                pass
    return total


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    n = os.cpu_count()
    server_cores, locust_cores = parse_cores(arg("--server-cores", "0-9")), parse_cores(arg("--locust-cores", "10-11"))
    users = dict(kv.split("=") for kv in arg("--users", "distilbert=1400,resnet50=225").split(","))
    models, limits_seq = arg("--models", "distilbert,resnet50").split(","), arg("--limits", "on,off,on").split(",")
    # each Locust user holds one keep-alive connection; Uvicorn 503s past this many open connections
    limit_concurrency = int(arg("--limit-concurrency", "4096"))
    # Uvicorn closes idle keep-alive connections after 5 s by default, the same as each user's 5 s period, so
    # the server closes connections just as clients reuse them (seen as resets). Read by start_server's uvicorn.
    keep_alive_s = os.environ["UVICORN_TIMEOUT_KEEP_ALIVE"] = arg("--keep-alive", "30")
    plugged = preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / arg("--out", "overload.csv")
    rows = []
    for model in models:
        u = int(users[model])
        for i, lim in enumerate(limits_seq):
            q, t = LIMITS[lim]
            server, health = start_server(server_cores, False, len(server_cores), "batched", q, t, limit_concurrency)
            try:
                tag = f"overload_{model}_{lim}_{i}"
                locust(USER_CLASS[model], u, WARMUP_S, RAW / f"warmup_{tag}", locust_cores, u / 5, check=False)
                vm0 = docker_cpu_s()
                locust(USER_CLASS[model], u, MEASURE_S, RAW / tag, locust_cores, u / 5, check=False)
                docker_pct = round((docker_cpu_s() - vm0) / MEASURE_S * 100)
                psutil.Process().cpu_affinity(list(range(n)))
                alive = server.poll() is None
                procs = [psutil.Process(server.pid), *psutil.Process(server.pid).children(recursive=True)] if alive else []
                rss = round(sum(p.memory_info().rss for p in procs) / 2**20) if alive else ""
                try:
                    health_ok = json.load(urllib.request.urlopen(URL + "/health", timeout=10))["status"] == "ok"
                except OSError:
                    health_ok = False
                rows.append({"model": model, "limits": lim, "max_queue": health["max_queue_sizes"][model],
                             "queue_timeout_ms": t, "users": u,
                             "target_req_per_s": u / 5, **parse_status(RAW / f"{tag}_stats.csv"),
                             "server_alive": alive, "health_ok": health_ok, "server_rss_mb": rss,
                             "limit_concurrency": limit_concurrency, "keep_alive_s": keep_alive_s, "docker_cpu_pct": docker_pct,
                             "torch_threads": health["torch_threads"], "server_cores": server_cores,
                             "locust_cores": locust_cores, **machine(), "power_plugged": plugged,
                             "max_batch_size": health["max_batch_size"], "max_wait_ms": health["max_wait_ms"]})
                print(rows[-1], flush=True)
            finally:
                psutil.Process().cpu_affinity(list(range(n)))
                if server.poll() is None:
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
