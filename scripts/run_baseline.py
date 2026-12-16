"""Run the Phase 1 baseline: for each model and user count, warm up 30 s (discarded), then measure 60 s.

Usage: uv run python scripts/run_baseline.py [--serial-distilbert] [--torch-threads N]
Without --torch-threads: threads = server cores, writes baseline.csv; with it, writes baseline_threadsN.csv.
Starts and stops the server itself. Server and Locust run on disjoint CPU cores.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
URL = "http://127.0.0.1:8000"
MODELS = {"resnet50": "ResnetUser", "distilbert": "DistilbertUser"}
USERS = [1, 10, 50, 100]
WARMUP_S, MEASURE_S = 30, 60
FIELDS = ["model", "users", "mode", "req_per_s", "p50_ms", "p95_ms", "p99_ms", "failures", "torch_threads",
          "server_cores", "locust_cores", "cpu_model", "logical_cores", "ram_gb", "commit"]


def parse_stats(path: Path) -> dict:
    """Pull the Aggregated row out of Locust's *_stats.csv."""
    with open(path, newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    return {"req_per_s": round(float(row["Requests/s"]), 2), "p50_ms": float(row["50%"]),
            "p95_ms": float(row["95%"]), "p99_ms": float(row["99%"]), "failures": int(row["Failure Count"])}


def start_server(cores: list[int], serial: bool, torch_threads: int):
    env = {**os.environ, "FERRY_TORCH_THREADS": str(torch_threads)}
    env["FERRY_MODE"] = "naive"  # the baseline is the unbatched server
    env.pop("FERRY_SERIAL", None)
    if serial:
        env["FERRY_SERIAL"] = "1"
    psutil.Process().cpu_affinity(cores)  # children inherit affinity
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000", "--log-level", "warning"],
                            cwd=ROOT, env=env)
    for _ in range(120):
        try:
            return proc, json.load(urllib.request.urlopen(URL + "/health"))
        except OSError:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("server did not start")


def locust(user_class: str, users: int, seconds: int, prefix: Path, cores: list[int]):
    psutil.Process().cpu_affinity(cores)
    subprocess.run([sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--headless", "--host", URL,
                    "-u", str(users), "-r", str(users), "--run-time", f"{seconds}s", "--csv", str(prefix),
                    "--only-summary", user_class], cwd=ROOT, check=True)


def machine() -> dict:
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True).stdout.strip() or platform.processor()
    return {"cpu_model": cpu, "logical_cores": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip()}


def main():
    serial_distil = "--serial-distilbert" in sys.argv
    n = os.cpu_count()
    # Default 0 = one torch thread per server core (the untuned Phase 1 baseline).
    t = int(sys.argv[sys.argv.index("--torch-threads") + 1]) if "--torch-threads" in sys.argv else 0
    locust_cores, server_cores = [n - 2, n - 1], list(range(n - 2))
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    plan = [("parallel", list(MODELS))] + ([("serial", ["distilbert"])] if serial_distil else [])
    for mode, models in plan:
        server, health = start_server(server_cores, mode == "serial", t or len(server_cores))
        try:
            for model in models:
                for users in USERS:
                    tag = f"{mode}_{model}_{users}"
                    locust(MODELS[model], users, WARMUP_S, RAW / f"warmup_{tag}", locust_cores)
                    locust(MODELS[model], users, MEASURE_S, RAW / tag, locust_cores)
                    rows.append({"model": model, "users": users, "mode": mode, **parse_stats(RAW / f"{tag}_stats.csv"),
                                 "torch_threads": health["torch_threads"], "server_cores": server_cores,
                                 "locust_cores": locust_cores, **machine()})
                    print(rows[-1], flush=True)
        finally:
            psutil.Process().cpu_affinity(list(range(n)))
            for p in psutil.Process(server.pid).children(recursive=True):
                p.kill()
            server.kill()
            server.wait()
    out = "baseline.csv" if not t else f"baseline_threads{t}.csv"
    with open(ROOT / "results" / out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
