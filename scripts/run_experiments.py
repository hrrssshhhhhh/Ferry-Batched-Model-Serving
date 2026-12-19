"""Phase 6 experiments: one entry point, one CSV per experiment, then the plots.

  exp1  batching on/off: modes naive (1 torch thread per request, many in parallel), batched (1 worker, 10 threads),
        batched-multi (N workers sharing 10 threads, N from --workers, default 2,5) x users 1,10,50,100,200
        -> results/exp1_batching.csv
  exp2  batched, max_batch_size 1,4,8,16,32, wait 5 ms, 50 users -> results/exp2_batch_size.csv
  exp3  batched, max_wait_ms 0,2,5,10,20,50, batch 8, 50 users -> results/exp3_wait.csv
  exp4  open loop at 2x the exp1 batched peak (--rate, else derived from exp1_batching.csv), queue limits on vs off
        -> results/exp4_backpressure.csv, plus per-10 s p99 and error counts -> results/exp4_backpressure_timeline.csv
  exp5  batched, backends torch, onnx, onnx-int8, 50 users -> results/exp5_backends.csv
  all   exp1..exp5 in order, then scripts/plot_results.py

Every point: both models (or --models), 3 repeats, fresh server per run, 30 s warm-up discarded, 60 s measured, server on
cores 0-9 and Locust on 10-11, PyTorch backend unless exp5, cache and rate limit off (every FERRY_* variable of this
shell is dropped; the server gets only what the harness sets). A run whose Locust stats history has a gap over 3 s
(machine stalled) is repeated on a fresh server, up to 3 attempts.
avg_batch_size: ferry_batch_size sum/count delta over the measured window (1 in naive mode, which has no batcher);
avg_queue_len: ferry_queue_length sampled every 2 s during the window (blank in naive mode).
Each row is appended to the CSV as soon as its run finishes. A run that fails (server will not start, Locust hangs,
froze in all attempts, laptop went on battery) is written with an `error` and the grid goes on. --resume skips points
already in the CSV without an error; without --resume an existing CSV is refused rather than mixed with new runs.
Preflight (AC, idle cores) once per experiment, retried for 5 min; power_plugged is re-read for every run.
--quick: 1 repeat, 10 s warm-up, 20 s measured, a reduced grid, relaxed idle-cores threshold (AC still required);
writes to results/raw/quick/ so it never touches the real CSVs.

Usage: uv run python -m scripts.run_experiments {exp1|exp2|exp3|exp4|exp5|all} [--quick] [--resume]
         [--models resnet50,distilbert] [--workers 2,5] [--rate resnet50=27,distilbert=140]
"""
import argparse
import csv
import os
import statistics
import threading
import time
import urllib.request
from pathlib import Path

import psutil
from prometheus_client.parser import text_string_to_metric_families

from scripts.run_baseline import (ATTEMPTS, MAX_GAP_S, MEASURE_S, MODELS, RAW, ROOT, URL, WARMUP_S, cpu_seconds,
                                  free_port, locust, machine, max_gap_s, on_ac, other_cpu_cores, parse_cores,
                                  parse_stats, preflight, start_server, stop_server)
from scripts.run_overload import LIMITS, USER_CLASS as OPEN_USER_CLASS, parse_status

SERVER_CORES, LOCUST_CORES = parse_cores("0-9"), parse_cores("10-11")
CSVS = {"exp1": "exp1_batching.csv", "exp2": "exp2_batch_size.csv", "exp3": "exp3_wait.csv",
        "exp4": "exp4_backpressure.csv", "exp5": "exp5_backends.csv"}
TIMELINE = "exp4_backpressure_timeline.csv"
# One run is identified by these; --resume skips a key already in the CSV without an error.
KEY = ["experiment", "model", "mode", "users", "backend", "batch_workers", "max_batch_size", "max_wait_ms", "limits",
       "run"]
FIELDS = KEY + ["threads", "target_req_per_s", "req_per_s", "p50_ms", "p95_ms", "p99_ms", "failures", "n_200", "n_429",
                "n_504", "n_5xx_other", "n_conn_err", "n_other", "avg_batch_size", "avg_queue_len", "server_alive",
                "other_cpu_cores", "max_gap_s", "attempts", "power_plugged", "cpu_model", "logical_cores", "ram_gb",
                "commit", "server_cores", "locust_cores", "error"]
TIMELINE_FIELDS = ["model", "limits", "run", "t_s", "n_200", "n_429", "n_err", "p99_200_ms"]
BACKENDS = ("torch", "onnx", "onnx-int8")
OVERHEAD_S = 15  # server start + stop per run, for the ETA


def grid(exp: str, models: list[str], quick: bool, workers: list[int], rates: dict[str, float]) -> list[dict]:
    """Every run of one experiment, repeats outermost so a drift over the night hits every point alike."""
    base = {"experiment": exp, "mode": "batched", "users": 50, "backend": "torch", "batch_workers": 1,
            "max_batch_size": 8, "max_wait_ms": 5, "limits": ""}
    out = []
    for run in range(1 if quick else 3):
        for model in models:
            if exp == "exp1":
                modes = [("naive", 1), ("batched", 1)] + [("batched-multi", n) for n in workers[:1 if quick else None]]
                pts = [{"mode": m, "batch_workers": n, "users": u} for m, n in modes
                       for u in ([10, 100] if quick else [1, 10, 50, 100, 200])]
            elif exp == "exp2":
                pts = [{"max_batch_size": b} for b in ([1, 8, 32] if quick else [1, 4, 8, 16, 32])]
            elif exp == "exp3":
                pts = [{"max_wait_ms": w} for w in ([0, 5, 50] if quick else [0, 2, 5, 10, 20, 50])]
            elif exp == "exp4":
                # OpenUser sends one request per user every 5 s
                pts = [{"limits": lim, "users": round(2 * rates[model] * 5)} for lim in ("on", "off")]
            else:  # exp5: rotate so no backend always goes first
                pts = [{"backend": b} for b in BACKENDS[run % 3:] + BACKENDS[:run % 3]]
            out += [base | {"model": model, "run": run} | p for p in pts]
    return out


def key(row: dict) -> tuple:
    return tuple(str(row[k]) for k in KEY)


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {key(r) for r in csv.DictReader(f) if not r["error"]}


def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Append and flush to disk now, so a crash later in the night keeps this run."""
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")  # a stray key must not end the night
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def parse_metrics(text: str, model: str) -> tuple[float, float, float | None, float]:
    """(ferry_batch_size sum, count, ferry_queue_length, finished requests) for one model from /metrics text;
    queue None if absent."""
    s = c = done = 0.0
    q = None
    for fam in text_string_to_metric_families(text):
        for smp in fam.samples:
            if smp.labels.get("model") != model:
                continue
            if smp.name == "ferry_batch_size_sum":
                s = smp.value
            elif smp.name == "ferry_batch_size_count":
                c = smp.value
            elif smp.name == "ferry_queue_length":
                q = smp.value
            elif smp.name == "ferry_requests_total":
                done += smp.value
    return s, c, q, done


def batch_queue_stats(before: tuple, after: tuple, queue_samples: list, naive: bool) -> dict:
    """avg batch size over the window from two /metrics snapshots, and the mean of the queue samples."""
    n = after[1] - before[1]
    avg_batch = 1 if naive else round((after[0] - before[0]) / n, 2) if n > 0 else ""
    qs = [q for q in queue_samples if q is not None]
    return {"avg_batch_size": avg_batch, "avg_queue_len": round(statistics.mean(qs), 2) if qs else ""}


def timeline(history_csv: Path, window: int = 10) -> list[dict]:
    """Per window from Locust's full stats history (one row per name per second, cumulative counts): 200s, 429s,
    other non-200s ("<path> [NNN]" rows) and the 200-only p99 Locust reports at the window's end (its "current"
    percentiles cover the last ~10 s)."""
    with open(history_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Name"] != "Aggregated"]
    if not rows:
        return []
    t0 = int(float(rows[0]["Timestamp"]))
    last: dict[int, dict] = {}  # window -> name -> row seen last in that window
    for r in rows:
        last.setdefault((int(float(r["Timestamp"])) - t0) // window, {})[r["Name"]] = r
    out, cum, prev = [], {}, {}
    span = int(float(rows[-1]["Timestamp"])) - t0 + 1
    for w in range(max(1, span // window)):  # a trailing part-window would read as a dip in the per-10 s counts
        cum |= {n: int(r["Total Request Count"]) for n, r in last.get(w, {}).items()}
        d = {n: c - prev.get(n, 0) for n, c in cum.items()}
        plain = [r for n, r in last.get(w, {}).items() if " [" not in n]
        p99 = plain[0]["99%"] if plain else "N/A"
        out.append({"t_s": (w + 1) * window, "n_200": sum(v for n, v in d.items() if " [" not in n),
                    "n_429": sum(v for n, v in d.items() if n.endswith("[429]")),
                    "n_err": sum(v for n, v in d.items() if " [" in n and not n.endswith("[429]")),
                    "p99_200_ms": "" if p99 == "N/A" else float(p99)})
        prev = dict(cum)
    return out


def exp1_peaks(path: Path) -> dict[str, float]:
    """Batched peak throughput per model from an exp1 CSV: the best median-over-repeats req/s across user counts."""
    by: dict[tuple, list] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] == "batched" and not r["error"]:
                by.setdefault((r["model"], r["users"]), []).append(float(r["req_per_s"]))
    peaks: dict[str, float] = {}
    for (model, _), v in by.items():
        peaks[model] = max(peaks.get(model, 0.0), statistics.median(v))
    return peaks


def open_loop_stats(st: dict, users: int) -> dict:
    """run_overload's parse_status in this CSV's columns: percentiles are of 200s only; 429 (the designed
    overload answer) is not a failure, every other non-200 and connection error is."""
    st = dict(st)
    st.pop("n_total")
    return st | {"p50_ms": st.pop("p50_200_ms"), "p95_ms": st.pop("p95_200_ms"), "p99_ms": st.pop("p99_200_ms"),
                 "failures": st["n_504"] + st["n_5xx_other"] + st["n_conn_err"] + st["n_other"],
                 "target_req_per_s": users / 5}


def scrape(model: str) -> tuple:
    return parse_metrics(urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode(), model)


def wait_idle(model: str, limit_s: int = 120) -> float:
    """Wait for the requests the stopped warm-up Locust left behind: uvicorn does not cancel a request whose client
    went away, so up to `users` of them would otherwise run inside the measured window. Idle = queue empty and no
    request finished for 2 s. Returns the seconds waited."""
    t0, last = time.perf_counter(), None
    while time.perf_counter() - t0 < limit_s:
        _, _, q, done = scrape(model)
        if done == last and not q:
            return time.perf_counter() - t0
        last = done
        time.sleep(2)
    raise RuntimeError(f"server still busy {limit_s} s after the warm-up")


def measure_once(spec: dict, tag: str, warm: int, measure: int) -> dict:
    """One fresh server, warm-up, measured window. Raises on anything that makes the run unusable."""
    exp, model, naive = spec["experiment"], spec["model"], spec["mode"] == "naive"
    threads = 1 if naive else len(SERVER_CORES)
    q, qt = LIMITS[spec["limits"]] if exp == "exp4" else LIMITS["off"]
    if exp == "exp4":  # see run_overload: uvicorn's 5 s keep-alive equals the open-loop period, causing resets
        os.environ["UVICORN_TIMEOUT_KEEP_ALIVE"] = "30"
    else:
        os.environ.pop("UVICORN_TIMEOUT_KEEP_ALIVE", None)
    server = None
    try:
        server, health = start_server(SERVER_CORES, False, threads, "naive" if naive else "batched", q, qt,
                                      4096 if exp == "exp4" else 512, backend=spec["backend"],
                                      max_batch_size=spec["max_batch_size"], max_wait_ms=spec["max_wait_ms"],
                                      batch_workers=spec["batch_workers"])
        want = {"mode": "naive" if naive else "batched", "backend": spec["backend"], "cache": False,
                "torch_threads": threads}
        if not naive:
            want |= {"batch_workers": spec["batch_workers"], "max_batch_size": spec["max_batch_size"],
                     "max_wait_ms": spec["max_wait_ms"], "max_queue_size": q}
        got = {k: health.get(k) for k in want}
        if got != want:
            raise RuntimeError(f"server settings {got} != wanted {want}")
        user_class = OPEN_USER_CLASS[model] if exp == "exp4" else MODELS[model]
        rate = spec["users"] / 5 if exp == "exp4" else None
        locust(user_class, spec["users"], warm, RAW / f"warmup_{tag}", LOCUST_CORES, rate, check=False)
        if exp != "exp4":  # exp4 keeps run_overload's method: the overload carries on into the measured window
            if (idle := wait_idle(model)) > 3:
                print(f"{tag}: waited {idle:.0f} s for warm-up leftovers", flush=True)
        m0, samples, stop = scrape(model), [], threading.Event()

        def sample():
            while not stop.wait(2):
                try:
                    samples.append(scrape(model)[2])
                except Exception:  # a missed sample must not end the run
                    pass

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        server_pids = {server.pid} | {p.pid for p in psutil.Process(server.pid).children(recursive=True)}
        before, t0 = cpu_seconds(), time.perf_counter()
        try:
            locust(user_class, spec["users"], measure, RAW / tag, LOCUST_CORES, rate, check=False,
                   full_history=exp == "exp4")
        finally:
            stop.set()
            sampler.join()
        other = other_cpu_cores(before, cpu_seconds(), server_pids, time.perf_counter() - t0)
        alive = server.poll() is None
        stats = batch_queue_stats(m0, scrape(model), samples, naive) if alive else {}
    finally:
        psutil.Process().cpu_affinity(list(range(os.cpu_count())))
        if server is not None:
            stop_server(server)
    if exp == "exp4":
        stats |= open_loop_stats(parse_status(RAW / f"{tag}_stats.csv"), spec["users"])
        # with limits on every request gets a fast answer, so a shortfall means Locust could not offer the rate
        if spec["limits"] == "on" and stats["req_per_s"] < 0.9 * stats["target_req_per_s"]:
            print(f"WARNING: {tag} offered {stats['req_per_s']} req/s of {stats['target_req_per_s']} wanted: "
                  "Locust is the bottleneck", flush=True)
    else:
        stats |= parse_stats(RAW / f"{tag}_stats.csv")
    if other > 1.0:
        print(f"WARNING: other processes used {other:.2f} cores during {tag}", flush=True)
    return stats | {"threads": health["torch_threads"], "server_alive": alive, "other_cpu_cores": round(other, 2),
                    "max_gap_s": max_gap_s(RAW / f"{tag}_stats_history.csv"),
                    "error": "" if alive else "server died during the run"}


def run_point(spec: dict, warm: int, measure: int) -> tuple[dict, list[dict]]:
    """Row (and exp4 timeline rows) for one point, with the freeze retry; never raises except on Ctrl+C."""
    base = "_".join(str(spec[k]) for k in KEY if spec[k] != "").replace(".", "p")
    for attempt in range(1, ATTEMPTS + 1):
        tag = f"{base}_a{attempt}"
        try:
            out = measure_once(spec, tag, warm, measure)
        except Exception as e:  # logged in the row; the night goes on
            print(f"ERROR in {tag}: {e!r}", flush=True)
            return {"error": repr(e)[:300], "attempts": attempt}, []
        if out["max_gap_s"] <= MAX_GAP_S:
            break
        print(f"WARNING: {tag} froze ({out['max_gap_s']} s with no Locust stats), attempt {attempt}/{ATTEMPTS} "
              "discarded", flush=True)
    else:
        out["error"] = f"froze in all {ATTEMPTS} attempts (max_gap_s={out['max_gap_s']})"
    tl = timeline(RAW / f"{tag}_stats_history.csv") if spec["experiment"] == "exp4" else []
    return out | {"attempts": attempt}, [{"model": spec["model"], "limits": spec["limits"], "run": spec["run"]} | t
                                          for t in tl]


def checked_preflight(max_load: float) -> None:
    """Preflight, retried for ~5 min so one busy moment does not cost a whole experiment."""
    for i in range(10):
        try:
            free_port()
            preflight(SERVER_CORES + LOCUST_CORES, max_load)
            return
        except (SystemExit, RuntimeError) as e:
            print(f"{e} (try {i + 1}/10)", flush=True)
            time.sleep(20)
    raise SystemExit("preflight kept failing; experiment skipped")


def run_experiment(exp: str, args, out_dir: Path, hw: dict) -> None:
    path = out_dir / CSVS[exp]
    if path.exists() and not args.resume:
        raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
    rates = {}
    if exp == "exp4":
        rates = dict((m, float(v)) for m, v in (kv.split("=") for kv in args.rate.split(","))) if args.rate else (
            exp1_peaks(out_dir / CSVS["exp1"]) if (out_dir / CSVS["exp1"]).exists() else {})
        if missing := set(args.models) - set(rates):
            raise SystemExit(f"exp4 needs the exp1 batched peak for {sorted(missing)}: pass --rate or run exp1 first")
        print(f"exp4 rates (exp1 batched peak, req/s): {rates}; open loop at 2x", flush=True)
    warm, measure = (10, 20) if args.quick else (WARMUP_S, MEASURE_S)
    done = done_keys(path)
    todo = [s for s in grid(exp, args.models, args.quick, args.workers, rates) if key(s) not in done]
    eta = len(todo) * (warm + measure + OVERHEAD_S)
    print(f"{exp}: {len(todo)} runs to do ({len(done)} already in {path.name}), "
          f"ETA {eta / 3600:.1f} h ({eta // 60} min)", flush=True)
    if not todo:
        return
    checked_preflight(50 if args.quick else 15)
    for i, spec in enumerate(todo, 1):
        row, tl = run_point(spec, warm, measure)
        plugged = on_ac()
        if not plugged and not row.get("error"):
            row["error"] = "on battery"
        row = spec | row | hw | {"power_plugged": plugged, "server_cores": SERVER_CORES, "locust_cores": LOCUST_CORES}
        append_rows(path, FIELDS, [row])
        if tl and not row["error"]:  # the plot has no error column to filter on; resume re-runs these
            append_rows(out_dir / TIMELINE, TIMELINE_FIELDS, tl)
        print(f"[{exp} {i}/{len(todo)}] {row}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiment", choices=[*CSVS, "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--models", default="resnet50,distilbert", type=lambda s: s.split(","))
    ap.add_argument("--workers", default="2,5", type=lambda s: [int(n) for n in s.split(",")],
                    help="exp1 batched-multi worker counts (10 threads shared)")
    ap.add_argument("--rate", help="exp4: exp1 batched peak req/s per model, e.g. resnet50=27,distilbert=140")
    args = ap.parse_args()
    if bad := set(args.models) - set(MODELS):
        raise SystemExit(f"unknown models {sorted(bad)}")
    for k in [k for k in os.environ if k.startswith("FERRY_")]:  # cache, rate limit, per-model queues: all off
        del os.environ[k]
    out_dir = ROOT / "results" / "raw" / "quick" if args.quick else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    hw = machine()
    exps = list(CSVS) if args.experiment == "all" else [args.experiment]
    if len(exps) > 1:  # exp4's user counts are not known before exp1, so count its runs without rates
        n = sum(len(grid(e, args.models, args.quick, args.workers, dict.fromkeys(args.models, 0))) for e in exps)
        per_run = (10 + 20 if args.quick else WARMUP_S + MEASURE_S) + OVERHEAD_S
        print(f"all: {n} runs in the full grid, ETA {n * per_run / 3600:.1f} h (less for points --resume skips)",
              flush=True)
    for exp in exps:
        try:
            run_experiment(exp, args, out_dir, hw)
        except SystemExit as e:
            if len(exps) == 1:
                raise
            print(f"SKIPPED {exp}: {e}", flush=True)
    if args.experiment == "all":
        from scripts.plot_results import plot_all

        plot_all(out_dir)


if __name__ == "__main__":
    main()
