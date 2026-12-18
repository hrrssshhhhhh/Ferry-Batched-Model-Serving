from scripts.run_baseline import parse_stats

CSV = """Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%
POST,/predict/x,10,1,5,5,1,9,1,9.5,0,5,6,6,7,8,9,9,9,9,9,9
,Aggregated,10,2,5,5,1,9,1,9.567,0,5,6,6,7,8,12,12,15,15,15,15
"""


def test_parse_stats_reads_aggregated_row(tmp_path):
    f = tmp_path / "x_stats.csv"
    f.write_text(CSV)
    assert parse_stats(f) == {"req_per_s": 9.57, "p50_ms": 5.0, "p95_ms": 12.0, "p99_ms": 15.0, "failures": 2}


def test_parse_cores():
    from scripts.run_baseline import parse_cores

    assert parse_cores("0-9") == list(range(10))
    assert parse_cores("10-11") == [10, 11]
    assert parse_cores("3") == [3]


OVERLOAD_CSV = """Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%
POST,/predict/x,100,0,50,50,1,90,1,1,0,50,60,60,70,80,90,90,95,95,95,95
POST,/predict/x [429],40,0,2,2,1,9,1,1,0,2,2,2,2,2,2,2,2,2,2,2
POST,/predict/x [504],5,5,2000,2000,1,9,1,1,0,2000,2000,2000,2000,2000,2000,2000,2000,2000,2000,2000
POST,/predict/x [503],2,2,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1
POST,/predict/x [0],3,3,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1
POST,/predict/x [400],1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1
,Aggregated,151,11,5,5,1,9,1,2.515,0,5,6,6,7,8,12,12,15,15,15,15
"""


def test_parse_status_splits_by_status(tmp_path):
    from scripts.run_overload import parse_status

    f = tmp_path / "x_stats.csv"
    f.write_text(OVERLOAD_CSV)
    assert parse_status(f) == {"n_200": 100, "n_429": 40, "n_504": 5, "n_5xx_other": 2, "n_conn_err": 3, "n_other": 1,
                               "p50_200_ms": 50.0, "p95_200_ms": 90.0, "p99_200_ms": 95.0,
                               "req_per_s": 2.52, "n_total": 151}


def test_other_cpu_cores_skips_server_idle_and_short_lived():
    from scripts.run_onnx import other_cpu_cores

    before = {0: 0.0, 1: 10.0, 2: 5.0, 3: 1.0}  # 0 idle, 1 server, 3 exits (or is Locust)
    after = {0: 99.0, 1: 70.0, 2: 35.0, 4: 50.0}  # 4 started mid-window
    assert other_cpu_cores(before, after, {1}, 60.0) == 0.5


HISTORY_HEADER = "Timestamp,User Count,Type,Name,Requests/s\n"


def test_max_gap_s(tmp_path):
    from scripts.run_baseline import max_gap_s

    f = tmp_path / "x_stats_history.csv"
    f.write_text(HISTORY_HEADER + "".join(f"{t},50,,Aggregated,140.0\n" for t in (100, 101, 102, 492, 493)))
    assert max_gap_s(f) == 390  # the Modern Standby freeze
    f.write_text(HISTORY_HEADER + "".join(f"{t},50,,Aggregated,140.0\n" for t in range(100, 160)))
    assert max_gap_s(f) == 1
    f.write_text(HISTORY_HEADER + "100,0,,Aggregated,0.0\n")
    assert max_gap_s(f) == 0
    f.write_text(HISTORY_HEADER)
    assert max_gap_s(f) == 0


def test_keep_awake_returns():
    from scripts.run_baseline import keep_awake

    assert keep_awake() is None
