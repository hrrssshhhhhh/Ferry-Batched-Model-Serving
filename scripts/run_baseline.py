"""Run the load-test benchmark (naive baselines and batched): for each model and user count, warm up 30 s (discarded), then measure 60 s.

Usage: uv run python scripts/run_baseline.py [--mode naive|batched] [--torch-threads N] [--out FILE]
         [--server-cores 0-9] [--locust-cores 10-11] [--serial-distilbert] [--models resnet50,distilbert] [--users 1,10]
Defaults: naive, threads = server cores. Output (in results/): batched.csv for batched, baseline.csv for naive,
baseline_threadsN.csv for naive with --torch-threads N, unless --out is given.
Starts and stops the server itself. Server and Locust run on disjoint CPU cores. A 10 s preflight aborts
the run if the laptop is on battery or the benchmark cores are busy.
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
          "server_cores", "locust_cores", "cpu_model", "logical_cores", "ram_gb", "commit",
          "power_plugged", "server_mode", "max_batch_size", "max_wait_ms"]


def parse_stats(path: Path) -> dict:
    """Pull the Aggregated row out of Locust's *_stats.csv."""
    with open(path, newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    return {"req_per_s": round(float(row["Requests/s"]), 2), "p50_ms": float(row["50%"]),
            "p95_ms": float(row["95%"]), "p99_ms": float(row["99%"]), "failures": int(row["Failure Count"])}


def parse_cores(spec: str) -> list[int]:
    """'0-9' -> [0..9]; '10-11' -> [10, 11]; '3' -> [3]."""
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def keep_awake() -> None:
    """Ask Windows not to sleep while this process lives (no admin, nothing persists): Modern Standby after 10 min
    without user input froze an unattended run for 390 s. No-op elsewhere."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)  # ES_CONTINUOUS | SYSTEM | DISPLAY_REQUIRED


def max_gap_s(history_csv: Path) -> int:
    """Largest gap in seconds between consecutive rows of Locust's *_stats_history.csv (one row per second when
    healthy); 0 for an empty or one-row file. A gap of several seconds means the whole machine stalled (sleep)."""
    with open(history_csv, newline="") as f:
        ts = [int(float(r["Timestamp"])) for r in csv.DictReader(f)]
    return max((b - a for a, b in zip(ts, ts[1:])), default=0)


def preflight(cores: list[int]) -> bool:
    """Abort rather than record junk: must be on AC with the benchmark cores mostly idle."""
    keep_awake()
    plugged = (psutil.sensors_battery() or type("B", (), {"power_plugged": True})).power_plugged
    load = psutil.cpu_percent(interval=10, percpu=True)
    avg = sum(load[c] for c in cores) / len(cores)
    if not plugged or avg >= 15:
        raise SystemExit(f"preflight failed: power_plugged={plugged}, avg load on cores {cores} = {avg:.0f}% (need AC and < 15%)")
    return plugged


def start_server(cores: list[int], serial: bool, torch_threads: int, mode: str = "naive",
                 max_queue: int = 100000, queue_timeout_ms: int = 600000, limit_concurrency: int = 512):
    env = {**os.environ, "FERRY_TORCH_THREADS": str(torch_threads), "FERRY_MODE": mode,
           "FERRY_MAX_BATCH_SIZE": "8", "FERRY_MAX_WAIT_MS": "5",
           # Phases 1-2 were measured with an unbounded queue (ResNet p50 was 5.5 s at 100 users); keep
           # reruns comparable instead of turning them into 429/504s under the Phase 3 defaults.
           "FERRY_MAX_QUEUE_SIZE": str(max_queue), "FERRY_QUEUE_TIMEOUT_MS": str(queue_timeout_ms)}
    env.pop("FERRY_SERIAL", None)
    if serial:
        env["FERRY_SERIAL"] = "1"
    psutil.Process().cpu_affinity(cores)  # children inherit affinity
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000", "--log-level", "warning",
                             # 512 is far above the <=100 closed-loop users: a safety net only. Every open
                             # connection counts, so open-loop overload runs with more users pass a higher limit.
                             "--limit-concurrency", str(limit_concurrency)],
                            cwd=ROOT, env=env)
    for _ in range(120):
        try:
            return proc, json.load(urllib.request.urlopen(URL + "/health"))
        except OSError:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("server did not start")


def locust(user_class: str, users: int, seconds: int, prefix: Path, cores: list[int], spawn_rate: float | None = None,
           check: bool = True):
    psutil.Process().cpu_affinity(cores)
    subprocess.run([sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--headless", "--host", URL,
                    "-u", str(users), "-r", str(spawn_rate or users), "--run-time", f"{seconds}s", "--csv", str(prefix),
                    "--only-summary", user_class], cwd=ROOT, check=check)


def machine() -> dict:
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True).stdout.strip() or platform.processor()
    return {"cpu_model": cpu, "logical_cores": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip()}


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    serial_distil = "--serial-distilbert" in sys.argv
    n = os.cpu_count()
    server_mode = arg("--mode", "naive")
    t = int(arg("--torch-threads", 0))  # 0 = one torch thread per server core
    locust_cores, server_cores = parse_cores(arg("--locust-cores", f"{n - 2}-{n - 1}")), parse_cores(arg("--server-cores", f"0-{n - 3}"))
    plugged = preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    models_sel = arg("--models", ",".join(MODELS)).split(",")
    users_sel = [int(u) for u in arg("--users", ",".join(map(str, USERS))).split(",")]
    plan = [("parallel", models_sel)] + ([("serial", ["distilbert"])] if serial_distil else [])
    for mode, models in plan:
        server, health = start_server(server_cores, mode == "serial", t or len(server_cores), server_mode)
        try:
            for model in models:
                for users in users_sel:
                    tag = f"{mode}_{model}_{users}"
                    locust(MODELS[model], users, WARMUP_S, RAW / f"warmup_{tag}", locust_cores)
                    locust(MODELS[model], users, MEASURE_S, RAW / tag, locust_cores)
                    rows.append({"model": model, "users": users, "mode": mode, **parse_stats(RAW / f"{tag}_stats.csv"),
                                 "torch_threads": health["torch_threads"], "server_cores": server_cores,
                                 "locust_cores": locust_cores, **machine(), "power_plugged": plugged,
                                 "server_mode": health["mode"], "max_batch_size": health.get("max_batch_size", ""),
                                 "max_wait_ms": health.get("max_wait_ms", "")})
                    print(rows[-1], flush=True)
        finally:
            psutil.Process().cpu_affinity(list(range(n)))
            for p in psutil.Process(server.pid).children(recursive=True):
                p.kill()
            server.kill()
            server.wait()
    default_out = "batched.csv" if server_mode == "batched" else ("baseline.csv" if not t else f"baseline_threads{t}.csv")
    out = arg("--out", default_out)
    with open(ROOT / "results" / out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
