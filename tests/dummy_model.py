from app.models.base import Model


class DummyModel(Model):
    """Doubles each number; no weights. Records batch sizes seen by predict."""

    name = "dummy"

    def __init__(self):
        self.batches = []

    def load(self) -> None:
        pass

    def preprocess(self, raw):
        if not isinstance(raw, (int, float)):
            raise ValueError("not a number")
        return raw

    def predict(self, batch):
        self.batches.append(len(batch))
        return [x * 2 for x in batch]

    def postprocess(self, outputs):
        return [{"value": o} for o in outputs]
