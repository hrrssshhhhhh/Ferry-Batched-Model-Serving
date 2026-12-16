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
