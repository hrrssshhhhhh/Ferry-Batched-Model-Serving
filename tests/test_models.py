import io

import pytest
from PIL import Image

from app.models.base import configure_torch_threads
from app.models.distilbert import DistilBert
from app.models.resnet import ResNet50
from tests.dummy_model import DummyModel


def test_run_uses_batch_of_one():
    m = DummyModel()
    assert m.run(3) == {"value": 6}
    assert m.batches == [1]


def test_batch_order_preserved():
    m = DummyModel()
    assert m.postprocess(m.predict([1, 2, 3])) == [{"value": 2}, {"value": 4}, {"value": 6}]


def test_preprocess_error_is_value_error():
    with pytest.raises(ValueError):
        DummyModel().run("x")


def test_resnet_rejects_garbage_bytes():
    with pytest.raises(ValueError, match="invalid image"):
        ResNet50().preprocess(b"not an image")


def test_resnet_rejects_decompression_bomb(monkeypatch):
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)  # bomb error fires at 2x this
    with pytest.raises(ValueError, match="invalid image"):
        ResNet50().preprocess(buf.getvalue())


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_distilbert_rejects_empty_text(text):
    with pytest.raises(ValueError, match="empty text"):
        DistilBert().preprocess(text)


def test_threads_env(monkeypatch):
    import torch

    orig = torch.get_num_threads()
    monkeypatch.setenv("FERRY_TORCH_THREADS", "2")
    try:
        assert configure_torch_threads() == 2
    finally:
        torch.set_num_threads(orig)


def test_resnet_sets_an_explicit_pixel_limit():
    assert Image.MAX_IMAGE_PIXELS == 25_000_000  # set on import of app.models.resnet


def test_resnet_refuses_decompression_bomb():
    buf = io.BytesIO()
    Image.new("1", (8000, 8000)).save(buf, "PNG")  # 64 MP in ~8 KB, over the 50 MP hard limit
    with pytest.raises(ValueError):
        ResNet50().preprocess(buf.getvalue())
