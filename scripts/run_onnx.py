"""Phase 4 speed benchmark: PyTorch vs ONNX Runtime fp32 vs ONNX Runtime INT8 on the same server, same workload.

--mode batched (default): batch 8, wait 5 ms, inference threads = server cores.
--mode naive: one request at a time, 1 inference thread (the tuned naive baseline that beat batched for ResNet-50
  in results/README.md); run it as a separate pass: --mode naive --out onnx_naive.csv.
Both: cache off, Phase 1-2 queue settings from start_server. FERRY_TORCH_THREADS also sets ONNX Runtime's
intra_op_num_threads. Backends alternate within each repeat, starting from a different backend each repeat; each run
starts a fresh server, warms up 30 s (discarded), measures 60 s. Rows record the ORT version and the first 12 hex of
the model file's sha256 ("" for torch).
Both backends run with thread spin-waiting off (OMP_WAIT_POLICY=PASSIVE from app/__init__.py, ORT allow_spinning=0;
see docs/LEARNING.md); the omp_wait_policy column records what the server reported.
other_cpu_cores: CPU used during the measured window by processes other than the server tree and Locust (Defender,
WMI providers, ...), in cores = CPU-seconds / wall seconds. Above 1.0 prints a warning: that run had a noisy machine.

Needs models/ from scripts.export_onnx.
Usage: uv run python -m scripts.run_onnx [--mode batched|naive] [--models resnet50,distilbert] [--users 50]
         [--repeats 3] [--server-cores 0-9] [--locust-cores 10-11] [--out onnx.csv]
Same preflight as run_baseline.py.
"""
import csv
import hashlib
import os
import sys
import time

import onnxruntime
import psutil

from app.models.onnx_backend import onnx_path
from scripts.run_baseline import (MODELS, RAW, ROOT, WARMUP_S, MEASURE_S, locust, machine, parse_cores, parse_stats,
                                  preflight, start_server)

BACKENDS = ("torch", "onnx", "onnx-int8")
FOLDERS = {"onnx": "onnx-fp32", "onnx-int8": "onnx-int8"}  # FERRY_BACKEND -> models/<name>/<folder>
FIELDS = ["model", "backend", "mode", "run", "users", "req_per_s", "p50_ms", "p95_ms", "p99_ms", "failures", "threads",
          "server_cores", "locust_cores", "cpu_model", "logical_cores", "ram_gb", "commit", "power_plugged",
          "max_batch_size", "max_wait_ms", "ort_version", "onnx_sha", "omp_wait_policy", "other_cpu_cores"]


def onnx_sha(model: str, backend: str) -> str:
    if backend == "torch":
        return ""
    return hashlib.sha256(onnx_path(model, FOLDERS[backend]).read_bytes()).hexdigest()[:12]


def cpu_seconds() -> dict[int, float]:
    """user+system CPU-seconds per pid; processes that vanish or refuse access are skipped."""
    out = {}
    for p in psutil.process_iter():
        try:
            t = p.cpu_times()
            out[p.pid] = t.user + t.system
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def other_cpu_cores(before: dict[int, float], after: dict[int, float], server_pids: set[int], wall_s: float) -> float:
    """Only pids alive at both snapshots count, which drops Locust (started and finished in between); the
    System Idle Process (pid 0) is not work. Pid reuse inside one window is ignored."""
    return sum(max(after[p] - before[p], 0.0) for p in before.keys() & after.keys()
               if p not in server_pids and p != 0) / wall_s


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    n = os.cpu_count()
    server_cores, locust_cores = parse_cores(arg("--server-cores", "0-9")), parse_cores(arg("--locust-cores", "10-11"))
    models, users, repeats = arg("--models", "resnet50,distilbert").split(","), int(arg("--users", "50")), int(arg("--repeats", "3"))
    mode = arg("--mode", "batched")
    if mode not in ("batched", "naive"):
        raise SystemExit(f"--mode must be batched or naive, got {mode!r}")
    threads = 1 if mode == "naive" else len(server_cores)
    os.environ.pop("FERRY_CACHE", None)  # cache stays off in every experiment
    plugged = preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / arg("--out", "onnx.csv")
    rows = []
    for model in models:
        for run in range(repeats):
            for backend in BACKENDS[run % len(BACKENDS):] + BACKENDS[:run % len(BACKENDS)]:  # rotate so no backend always goes first
                os.environ["FERRY_BACKEND"] = backend  # start_server passes os.environ on
                server, health = start_server(server_cores, False, threads, mode)
                try:
                    assert health["backend"] == backend and health["mode"] == mode and health["cache"] is False, health
                    tag = f"onnx_{mode}_{model}_{backend}_{run}"
                    locust(MODELS[model], users, WARMUP_S, RAW / f"warmup_{tag}", locust_cores)
                    server_pids = {server.pid} | {p.pid for p in psutil.Process(server.pid).children(recursive=True)}
                    before, t0 = cpu_seconds(), time.perf_counter()
                    locust(MODELS[model], users, MEASURE_S, RAW / tag, locust_cores)
                    other = other_cpu_cores(before, cpu_seconds(), server_pids, time.perf_counter() - t0)
                    if other > 1.0:
                        print(f"WARNING: other processes used {other:.2f} cores during {tag}", flush=True)
                    rows.append({"model": model, "backend": backend, "mode": mode, "run": run, "users": users,
                                 **parse_stats(RAW / f"{tag}_stats.csv"), "threads": health["torch_threads"],
                                 "server_cores": server_cores, "locust_cores": locust_cores, **machine(),
                                 "power_plugged": plugged, "max_batch_size": health.get("max_batch_size", ""),
                                 "max_wait_ms": health.get("max_wait_ms", ""), "ort_version": onnxruntime.__version__,
                                 "onnx_sha": onnx_sha(model, backend),
                                 "omp_wait_policy": health.get("omp_wait_policy"), "other_cpu_cores": round(other, 2)})
                    print(rows[-1], flush=True)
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
