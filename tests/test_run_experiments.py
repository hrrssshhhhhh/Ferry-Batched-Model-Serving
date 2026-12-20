from prometheus_client import generate_latest

from app.metrics import make_metrics
from scripts.run_experiments import (FIELDS, KEY, append_rows, batch_queue_stats, done_keys, exp1_peaks, grid,
                                     open_loop_stats, parse_metrics, timeline)

MODELS = ["resnet50", "distilbert"]


def test_grid_sizes_and_points():
    assert len(grid("exp1", MODELS, False, [2, 5], {})) == 2 * 4 * 5 * 3
    assert len(grid("exp2", MODELS, False, [2, 5], {})) == 30
    assert len(grid("exp3", MODELS, False, [2, 5], {})) == 36
    assert len(grid("exp5", MODELS, False, [2, 5], {})) == 18
    e4 = grid("exp4", MODELS, False, [2, 5], {"resnet50": 27.0, "distilbert": 140.0})
    assert len(e4) == 12 and {(r["model"], r["users"]) for r in e4} == {("resnet50", 270), ("distilbert", 1400)}
    multi = [r for r in grid("exp1", ["resnet50"], False, [2, 5], {}) if r["mode"] == "batched-multi"]
    assert {r["batch_workers"] for r in multi} == {2, 5}
    q = grid("exp1", ["distilbert"], True, [2, 5], {})
    assert {r["run"] for r in q} == {0} and {r["batch_workers"] for r in q} == {1, 2}
    assert [r["backend"] for r in grid("exp5", ["resnet50"], False, [], {})][3:6] == ["onnx", "onnx-int8", "torch"]
    keys = [tuple(r[k] for k in KEY) for e in ("exp1", "exp2", "exp3", "exp5") for r in grid(e, MODELS, False, [2, 5], {})]
    assert len(keys) == len(set(keys))  # resume would merge distinct points otherwise


def test_append_and_resume_keys(tmp_path):
    path = tmp_path / "x.csv"
    a, b = grid("exp2", ["distilbert"], True, [], {})[:2]
    append_rows(path, FIELDS, [a | {"req_per_s": 10.5, "error": ""}])
    append_rows(path, FIELDS, [b | {"error": "RuntimeError('server did not start')", "stray": 1}])
    assert path.read_text().count("experiment,") == 1  # one header
    done = done_keys(path)
    assert done == {tuple(str(a[k]) for k in KEY)}  # the failed run is retried on resume
    assert done_keys(tmp_path / "missing.csv") == set()


def test_parse_metrics_reads_batch_sum_count_and_queue():
    mx = make_metrics()
    for n in (8, 8, 4):
        mx.batch_size.labels("distilbert").observe(n)
    mx.batch_size.labels("resnet50").observe(2)
    mx.queue_length.labels("distilbert").set(3)
    text = generate_latest(mx.registry).decode()
    mx.requests.labels("distilbert", "torch", "200").inc(5)
    mx.requests.labels("distilbert", "torch", "429").inc(2)
    text = generate_latest(mx.registry).decode()
    assert parse_metrics(text, "distilbert") == (20.0, 3.0, 3.0, 7.0)
    assert parse_metrics(text, "resnet50") == (2.0, 1.0, None, 0.0)


def test_batch_queue_stats():
    assert batch_queue_stats((20, 3, 0), (100, 13, 0), [1.0, 2.0, None, 4.0], False) == {
        "avg_batch_size": 8.0, "avg_queue_len": 2.33}
    assert batch_queue_stats((0, 0, None), (0, 0, None), [None], True) == {"avg_batch_size": 1, "avg_queue_len": ""}
    assert batch_queue_stats((5, 1, 0), (5, 1, 0), [], False) == {"avg_batch_size": "", "avg_queue_len": ""}


HIST = "Timestamp,User Count,Type,Name,Requests/s,99%,Total Request Count\n"


def test_timeline_windows(tmp_path):
    f = tmp_path / "h.csv"
    lines = []
    for t in range(100, 125):  # 25 s: windows 0-9, 10-19, 20-24
        lines += [f"{t},10,POST,/p,1,{t},{(t - 99) * 10}", f"{t},10,POST,/p [429],1,5,{(t - 99) * 2}",
                  f"{t},10,,Aggregated,1,{t},0"]
    f.write_text(HIST + "\n".join(lines) + "\n")
    assert timeline(f) == [
        {"t_s": 10, "n_200": 100, "n_429": 20, "n_err": 0, "p99_200_ms": 109.0},
        {"t_s": 20, "n_200": 100, "n_429": 20, "n_err": 0, "p99_200_ms": 119.0}]  # 20-24 s is a part-window
    f.write_text(HIST + "\n".join(lines[:-1] + ["119,10,POST,/p [504],1,2000,7"]) + "\n")
    assert timeline(f)[1]["n_err"] == 7
    f.write_text(HIST + "100,0,POST,/p,0,N/A,0\n")
    assert timeline(f) == [{"t_s": 10, "n_200": 0, "n_429": 0, "n_err": 0, "p99_200_ms": ""}]


def test_exp1_peaks(tmp_path):
    path = tmp_path / "e1.csv"
    rows = [{"experiment": "exp1", "model": "resnet50", "mode": m, "users": u, "run": r, "req_per_s": v, "error": e}
            for m, u, r, v, e in [("batched", 50, 0, 20, ""), ("batched", 50, 1, 30, ""), ("batched", 50, 2, 26, ""),
                                  ("batched", 100, 0, 99, "froze"), ("batched", 100, 1, 24, ""),
                                  ("naive", 50, 0, 500, "")]]
    append_rows(path, FIELDS, rows)
    assert exp1_peaks(path) == {"resnet50": 26.0}


def test_open_loop_stats_fits_csv():
    st = {"n_200": 100, "n_429": 40, "n_504": 5, "n_5xx_other": 2, "n_conn_err": 3, "n_other": 1, "p50_200_ms": 50.0,
          "p95_200_ms": 90.0, "p99_200_ms": 95.0, "req_per_s": 2.52, "n_total": 151}
    out = open_loop_stats(st, 1400)
    assert set(out) <= set(FIELDS)
    assert out["failures"] == 11 and out["p99_ms"] == 95.0 and out["target_req_per_s"] == 280


def test_medians_skip_blank():
    from scripts.plot_results import medians

    rows = [{"m": "a", "v": "1"}, {"m": "a", "v": "5"}, {"m": "a", "v": "3"}, {"m": "b", "v": ""}, {"m": "b", "v": "2"}]
    assert medians(rows, ["m"], "v") == {("a",): 3.0, ("b",): 2.0}
