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


def test_batched_server_matches_naive_for_distilbert(monkeypatch, bert):
    import threading

    from fastapi.testclient import TestClient

    from app.main import create_app

    texts = ["Great.", "I loved this movie, it was wonderful and moving " * 3, "This was a terrible, boring film."]
    monkeypatch.setenv("FERRY_MODE", "batched")
    monkeypatch.setenv("FERRY_MAX_WAIT_MS", "200")
    got = {}
    with TestClient(create_app({"distilbert": bert})) as c:

        def hit(t):
            got[t] = c.post("/predict/distilbert", json={"text": t}).json()

        ts = [threading.Thread(target=hit, args=(t,)) for t in texts]
        [t.start() for t in ts]
        [t.join() for t in ts]
    for t in texts:
        assert got[t]["result"]["label"] == bert.run(t)["label"]
        assert got[t]["result"]["score"] == pytest.approx(bert.run(t)["score"], abs=1e-4)
