import random
from pathlib import Path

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
