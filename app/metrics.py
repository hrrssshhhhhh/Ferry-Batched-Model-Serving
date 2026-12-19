from types import SimpleNamespace

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


def make_metrics() -> SimpleNamespace:
    """Fresh registry plus its metrics; one per app so tests that build many apps do not collide."""
    r = CollectorRegistry()
    return SimpleNamespace(
        registry=r,
        requests=Counter("ferry_requests_total", "Predict requests by outcome", ["model", "version", "status"], registry=r),
        latency=Histogram("ferry_request_latency_seconds", "Predict request latency", ["model", "version"], registry=r,
                          buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10)),
        queue_length=Gauge("ferry_queue_length", "Requests waiting in the batcher queue", ["model"], registry=r),
        batch_size=Histogram("ferry_batch_size", "Items per model call", ["model"], registry=r,
                             buckets=(1, 2, 4, 8, 16, 32, 64)),
        cache=Counter("ferry_cache_requests_total", "Cache lookups", ["model", "result"], registry=r),
    )
