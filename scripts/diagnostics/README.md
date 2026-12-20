# Experiment 4 diagnostics

Scripts used on 2026-12-20 to find why Experiment 4 with queue limits on served less than with limits off. The answer was the load generator; the story and numbers are in `results/README.md`, "How Experiment 4 was fixed". They are kept so the evidence can be reproduced; nothing in the server or the experiment harness uses them.

| file | what it does |
|---|---|
| `diagapp.py` | Wraps the Ferry app (`app.main:app`). Records the server-side arrival time, finish time and status of every `/predict`, and every ~5 ms the event-loop lag, the DistilBERT queue length and the number of batches in flight. `GET /diag_dump?path=...` writes them to a JSON file. |
| `clientlog_locustfile.py` | `DistilbertOpenUser` from `loadtest/locustfile.py` plus a log of each request's client-side send time, written to the file named by `SENDLOG` when Locust quits. Both logs use `time.perf_counter`, which is one system-wide clock on Windows, so client and server times can be compared directly. |
| `shed_diag2.py` | Starts `diagapp` (batched, limits on: queue 64, 2 s timeout, 10 torch threads, server on cores 0-9), runs a 30 s warm-up and a 60 s DistilBERT open loop at 150 req/s with `clientlog_locustfile.py` (Locust on cores 10-11), then dumps both logs: `shed2_dump.json` (server) and `shed2_sent.json` (client). |
| `exp4_diag_fixed.py` | DistilBERT, limits on, open loop at 150, 296 and 150 req/s on the normal server (fresh server per point, 30 s warm-up, 60 s measured). Writes one line per point to `exp4_diag_fixed.jsonl`: Locust's arrival rate, 200s per second, 429/504 counts, p50/p99, the server's own `/metrics` counts and per-thread server CPU. |

Run from the repo root, on the benchmark setup (at least 12 logical cores, on AC, other apps closed, port 8000 free); each takes a few minutes:

```powershell
uv run python scripts/diagnostics/shed_diag2.py
uv run python scripts/diagnostics/exp4_diag_fixed.py
```

The scripts import `scripts.run_baseline` and `scripts.run_overload` from the current directory, so they must be started from the repo root. Outputs are written next to the scripts (git-ignored); Locust's raw CSVs go to `results/raw/`. `exp4_diag_fixed.py` appends to its output file, so move an old one aside first.

The data from Dec 20 is in `results/raw/diag_2026-12-20/` (git-ignored, on the benchmark laptop only): `shed_dump.json` is the server-side dump before the pacing fix (826f26b; its client log was overwritten), `shed2_dump.json` and `shed2_sent.json` are after it, and `exp4_diag_*.jsonl` are the earlier rate checks (`exp4_diag.jsonl` and `exp4_diag_jitter.jsonl` before and after 3c602af, `exp4_diag_base.jsonl` limits off and closed loop, `exp4_diag_night.jsonl` the 16:20 check, `exp4_diag_fixed.jsonl` after 826f26b). Earlier variants of these scripts that produced those older files are not kept.
