"""Run the instrumented app at limits on (queue 64, 2 s), DistilBERT open loop at 150 req/s; dump timelines.
Usage (repo root): uv run python <this file>"""
import os
import subprocess
import sys
import time
import urllib.request
sys.path.insert(0, os.getcwd())
import psutil
from scripts.run_baseline import RAW, URL, free_port, locust, preflight
from scripts.run_overload import parse_status

S = os.path.dirname(os.path.abspath(__file__))
SERVER, LOC, RATE = list(range(10)), [10, 11], 150
preflight(SERVER + LOC)
free_port()
env = {k: v for k, v in os.environ.items() if not k.startswith("FERRY_")}
env |= {"FERRY_TORCH_THREADS": "10", "FERRY_MODE": "batched", "FERRY_MAX_BATCH_SIZE": "8", "FERRY_MAX_WAIT_MS": "5",
        "FERRY_BATCH_WORKERS": "1", "FERRY_MAX_QUEUE_SIZE": "64", "FERRY_QUEUE_TIMEOUT_MS": "2000",
        "PYTHONPATH": S + os.pathsep + os.getcwd()}
psutil.Process().cpu_affinity(SERVER)
srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "diagapp:app", "--port", "8000", "--log-level", "warning",
                        "--limit-concurrency", "4096", "--timeout-keep-alive", "30"], env=env)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(URL + "/health", timeout=5)
            break
        except OSError:
            time.sleep(1)
    users = RATE * 5
    locust("DistilbertOpenUser", users, 30, RAW / "shed2_warm", LOC, users / 5, check=False)
    t_measure = time.perf_counter()
    psutil.Process().cpu_affinity(LOC)
    lenv = {**os.environ, "SENDLOG": os.path.join(S, "shed2_sent.json"),
            "PYTHONPATH": os.path.join(os.getcwd(), "loadtest")}
    subprocess.run([sys.executable, "-m", "locust", "-f", os.path.join(S, "clientlog_locustfile.py"), "--headless",
                    "--host", URL, "-u", str(users), "-r", str(users / 5), "--run-time", "60s", "--csv",
                    str(RAW / "shed2"), "--only-summary", "LoggedDistilbertOpenUser"], env=lenv, timeout=200)
    out = os.path.join(S, "shed2_dump.json")
    print(urllib.request.urlopen(f"{URL}/diag_dump?path={out}", timeout=60).read().decode())
    print("locust", parse_status(RAW / "shed2_stats.csv"))
finally:
    psutil.Process().cpu_affinity(list(range(os.cpu_count())))
    for p in psutil.Process(srv.pid).children(recursive=True):
        p.kill()
    srv.kill()
    srv.wait()
