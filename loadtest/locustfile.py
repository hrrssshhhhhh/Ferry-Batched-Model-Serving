import os
import random
import time
from pathlib import Path
from uuid import uuid4

import gevent

from locust import HttpUser, constant, constant_throughput, task

DATA = Path(__file__).parent / "data"
IMAGES = [p.read_bytes() for p in sorted(DATA.glob("*.jpg"))]
SENTENCES = DATA.joinpath("sentences.txt").read_text(encoding="utf-8").splitlines()


# Pick one at run time by class name: `locust ... ResnetUser` or `DistilbertUser`.
class ResnetUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict/resnet50", files={"file": ("x.jpg", random.choice(IMAGES), "image/jpeg")})


class DistilbertUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict/distilbert", json={"text": random.choice(SENTENCES)})


class OpenUser(HttpUser):
    """Open loop for overload runs: each user sends one request every 5 s no matter how slow the
    server gets, so total arrival rate = users / 5 (for 200 req/s use -u 1000). It stays open loop as
    long as responses take under 5 s, which the server's 2 s queue timeout keeps true.
    Every non-200 answer is counted under its own name "<path> [<status>]" ([0] = connection error),
    so the plain "<path>" row holds only 200s and its percentiles are clean. 429 is the expected
    overload answer and not a failure; failures are every other non-200 and connection errors."""

    abstract = True
    wait_time = constant_throughput(0.2)

    def on_start(self):
        # Locust starts each second's spawn_rate users together and constant_throughput keeps their phase,
        # so without this the "steady" rate arrives as one burst per second.
        gevent.sleep(random.uniform(0, 5))
        # constant_throughput paces from _cp_last_run, set when the user was created; without this reset the
        # first wait subtracts the sleep above and the user falls back into its spawn cohort after one request
        self._cp_last_run = time.perf_counter()

    def post(self, path, **kwargs):
        with self.client.post(path, catch_response=True, **kwargs) as r:
            if r.status_code != 200:
                r.request_meta["name"] = f"{path} [{r.status_code}]"
            if r.status_code == 429:
                r.success()


class ResnetOpenUser(OpenUser):
    @task
    def predict(self):
        self.post("/predict/resnet50", files={"file": ("x.jpg", random.choice(IMAGES), "image/jpeg")})


class DistilbertOpenUser(OpenUser):
    @task
    def predict(self):
        self.post("/predict/distilbert", json={"text": random.choice(SENTENCES)})


REPEAT_RATE = 0.25


class CacheUser(HttpUser):
    """Cache run (server started with FERRY_CACHE=1, or without for the off baseline): a request repeats an
    input sent earlier with probability REPEAT_RATE, else sends a new unique one. History is shared by all users
    of a class in this Locust process. Cache hits (`"cached": true`) are counted under "<path> [hit]", so the
    plain "<path>" row holds misses only."""

    abstract = True
    wait_time = constant(0)
    sent: list

    def pick(self, fresh):
        if self.sent and random.random() < REPEAT_RATE:
            return random.choice(self.sent)
        self.sent.append(x := fresh())
        return x

    def post(self, path, **kwargs):
        with self.client.post(path, catch_response=True, **kwargs) as r:
            if r.status_code == 200 and r.json()["cached"]:
                r.request_meta["name"] = f"{path} [hit]"


class ResnetCacheUser(CacheUser):
    sent = []

    @task
    def predict(self):
        # bytes after the JPEG end marker: same picture, new cache key
        img = self.pick(lambda: random.choice(IMAGES) + os.urandom(8))
        self.post("/predict/resnet50", files={"file": ("x.jpg", img, "image/jpeg")})


class DistilbertCacheUser(CacheUser):
    sent = []

    @task
    def predict(self):
        self.post("/predict/distilbert", json={"text": self.pick(lambda: f"{random.choice(SENTENCES)} {uuid4().hex[:8]}")})
