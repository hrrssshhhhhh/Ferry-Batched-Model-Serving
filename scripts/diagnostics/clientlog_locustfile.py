"""DistilbertOpenUser plus a record of each request's client-side send time; written to SENDLOG on quit."""
import json
import os
import time
from locust import events
from locustfile import DistilbertOpenUser as _Base  # noqa: F401  (loadtest/ on PYTHONPATH, set by shed_diag2.py)

SENT = []


class LoggedDistilbertOpenUser(_Base):
    def post(self, path, **kwargs):
        SENT.append(time.perf_counter())
        return super().post(path, **kwargs)


@events.quitting.add_listener
def _dump(environment, **kw):
    with open(os.environ["SENDLOG"], "w") as f:
        json.dump(SENT, f)
