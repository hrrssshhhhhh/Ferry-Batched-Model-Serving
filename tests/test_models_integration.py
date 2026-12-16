import io

import pytest
from PIL import Image

from app.models.distilbert import DistilBert
from app.models.resnet import ResNet50

pytestmark = pytest.mark.integration


def test_resnet_top5():
    m = ResNet50()
    m.load()
    buf = io.BytesIO()
    Image.effect_noise((256, 256), 64).convert("RGB").save(buf, "PNG")
    preds = m.run(buf.getvalue())["predictions"]
    scores = [p["score"] for p in preds]
    assert len(scores) == 5
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) <= 1.0 + 1e-6


@pytest.fixture(scope="module")
def bert():
    m = DistilBert()
    m.load()
    return m


def test_distilbert_sentiment(bert):
    assert bert.run("I loved this movie, it was wonderful.")["label"] == "POSITIVE"
    assert bert.run("This was a terrible, boring film.")["label"] == "NEGATIVE"


def test_distilbert_batch_matches_single(bert):
    texts = ["Great.", "I loved this movie, it was wonderful and moving " * 3, "This was a terrible, boring film."]
    singles = [bert.run(t) for t in texts]
    batched = bert.postprocess(bert.predict([bert.preprocess(t) for t in texts]))
    assert len(batched) == 3
    for s, b in zip(singles, batched):
        assert s["label"] == b["label"]
        assert s["score"] == pytest.approx(b["score"], abs=1e-4)
