"""exp4 diagnostic after the pacing fix (826f26b): DistilBERT batched, limits on (queue 64, 2 s), open loop at
150, 296 and 150 req/s; records Locust counts, the server's own /metrics counts and per-thread server CPU.
Usage (from repo root): uv run python <this file>"""
import os
import sys
import json
sys.path.insert(0, os.getcwd())
import psutil
import re
import urllib.request
from scripts.run_baseline import RAW, locust, preflight, start_server, stop_server
from scripts.run_overload import parse_status

os.environ["UVICORN_TIMEOUT_KEEP_ALIVE"] = "30"
SERVER, LOC = list(range(10)), [10, 11]
POINTS = [(10, 150), (10, 296), (10, 150)]  # (torch threads, target req/s)
WARM, MEAS = 30, 60
OUT = os.path.join(os.path.dirname(__file__), "exp4_diag_fixed.jsonl")


def server_counts():
    """Per-status DistilBERT request counts from the server's own /metrics (all versions summed)."""
    txt = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=10).read().decode()
    out = {}
    for m in re.finditer(r'^ferry_requests_total\{([^}]*)\} ([0-9.e+]+)$', txt, re.M):
        lab = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        if lab.get("model") == "distilbert":
            out[lab["status"]] = out.get(lab["status"], 0) + float(m.group(2))
    return out


def thread_cpu(pid):
    procs = [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
    return {(p.pid, t.id): t.user_time + t.system_time for p in procs for t in p.threads()}


preflight(SERVER + LOC)
for threads, rate in POINTS:
    users = rate * 5
    server, health = start_server(SERVER, False, threads, "batched", 64, 2000, 4096)
    try:
        tag = f"diagf_t{threads}_r{rate}"
        locust("DistilbertOpenUser", users, WARM, RAW / f"warmup_{tag}", LOC, users / 5, check=False)
        psutil.Process().cpu_affinity(list(range(os.cpu_count())))
        c0, m0 = thread_cpu(server.pid), server_counts()
        locust("DistilbertOpenUser", users, MEAS, RAW / tag, LOC, users / 5, check=False)
        c1, m1 = thread_cpu(server.pid), server_counts()
        d = sorted(((c1[k] - c0.get(k, 0)) / MEAS for k in c1), reverse=True)
        st = parse_status(RAW / f"{tag}_stats.csv")
        row = {"threads": threads, "target": rate, "arrival": st["req_per_s"], "ok_per_s": round(st["n_200"] / MEAS, 1),
               "n_429": st["n_429"], "n_504": st["n_504"], "p50": st["p50_200_ms"], "p99": st["p99_200_ms"],
               "server_cores_used": round(sum(d), 2), "server_counts": {k: m1[k] - m0.get(k, 0) for k in m1}, "top_threads_cores": [round(x, 2) for x in d[:14]]}
        print(row, flush=True)
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
    finally:
        psutil.Process().cpu_affinity(list(range(os.cpu_count())))
        stop_server(server)
