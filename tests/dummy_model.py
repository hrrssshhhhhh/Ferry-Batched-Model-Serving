import time

from app.models.base import Model


class DummyModel(Model):
    """Doubles each number; no weights. Records batch sizes seen by predict."""

    name = "dummy"
    version = "1"
    input_kind = "text"

    def __init__(self, delay=0.0):
        self.batches = []
        self.delay = delay

    def load(self) -> None:
        pass

    def preprocess(self, raw):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("not a number")
        return raw

    def predict(self, batch):
        self.batches.append(len(batch))
        time.sleep(self.delay)
        return [x * 2 for x in batch]

    def postprocess(self, outputs):
        return [{"value": o} for o in outputs]


class DummyFileModel(DummyModel):
    """Takes uploaded bytes; returns their length."""

    name = "dummyfile"
    input_kind = "file"

    def preprocess(self, raw):
        if not raw:
            raise ValueError("empty file")
        return len(raw)
