"""Phase 4 speed benchmark: the batched server with PyTorch vs ONNX Runtime fp32 vs ONNX Runtime INT8, same workload and
batch settings (batch 8, wait 5 ms, cache off, Phase 1-2 queue settings from start_server). Backends alternate within
each repeat; each run starts a fresh server, warms up 30 s (discarded), measures 60 s. Inference threads = server
cores for every backend (FERRY_TORCH_THREADS also sets ONNX Runtime's intra_op_num_threads).

Needs models/ from scripts.export_onnx.
Usage: uv run python -m scripts.run_onnx [--models resnet50,distilbert] [--users 50] [--repeats 3]
         [--server-cores 0-9] [--locust-cores 10-11] [--out onnx.csv]
Same preflight as run_baseline.py.
"""
import csv
import os
import sys

import psutil

from scripts.run_baseline import (MODELS, RAW, ROOT, WARMUP_S, MEASURE_S, locust, machine, parse_cores, parse_stats,
                                  preflight, start_server)

BACKENDS = ("torch", "onnx", "onnx-int8")
FIELDS = ["model", "backend", "run", "users", "req_per_s", "p50_ms", "p95_ms", "p99_ms", "failures", "threads",
          "server_cores", "locust_cores", "cpu_model", "logical_cores", "ram_gb", "commit", "power_plugged",
          "max_batch_size", "max_wait_ms"]


def main():
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    n = os.cpu_count()
    server_cores, locust_cores = parse_cores(arg("--server-cores", "0-9")), parse_cores(arg("--locust-cores", "10-11"))
    models, users, repeats = arg("--models", "resnet50,distilbert").split(","), int(arg("--users", "50")), int(arg("--repeats", "3"))
    os.environ.pop("FERRY_CACHE", None)  # cache stays off in every experiment
    plugged = preflight(server_cores + locust_cores)
    RAW.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / arg("--out", "onnx.csv")
    rows = []
    for model in models:
        for run in range(repeats):
            for backend in BACKENDS:
                os.environ["FERRY_BACKEND"] = backend  # start_server passes os.environ on
                server, health = start_server(server_cores, False, len(server_cores), "batched")
                try:
                    assert health["backend"] == backend and health["cache"] is False, health
                    tag = f"onnx_{model}_{backend}_{run}"
                    locust(MODELS[model], users, WARMUP_S, RAW / f"warmup_{tag}", locust_cores)
                    locust(MODELS[model], users, MEASURE_S, RAW / tag, locust_cores)
                    rows.append({"model": model, "backend": backend, "run": run, "users": users,
                                 **parse_stats(RAW / f"{tag}_stats.csv"), "threads": health["torch_threads"],
                                 "server_cores": server_cores, "locust_cores": locust_cores, **machine(),
                                 "power_plugged": plugged, "max_batch_size": health["max_batch_size"],
                                 "max_wait_ms": health["max_wait_ms"]})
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
