import random
from pathlib import Path

from locust import HttpUser, constant, task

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
