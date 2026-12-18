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


def test_onnx_backend_missing_file_says_how_to_export(monkeypatch, tmp_path):
    from app.models import onnx_backend, registry

    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="export_onnx"):
        onnx_backend.ResNet50Onnx("onnx-int8").load()


def test_onnx_backend_refuses_stale_export(monkeypatch, tmp_path):
    import json

    from app.models import onnx_backend, registry

    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    folder = tmp_path / "resnet50" / "onnx-fp32"
    folder.mkdir(parents=True)  # manifest only, no model.onnx: the check must fail before a session is opened
    (folder / "manifest.json").write_text(json.dumps({"source": "OLD_WEIGHTS", "precision": "fp32", "opset": 18}))
    with pytest.raises(RuntimeError, match="stale export: .*'OLD_WEIGHTS'.*export_onnx"):
        onnx_backend.ResNet50Onnx("onnx-fp32").load()


def test_onnx_versions_differ_from_torch():
    from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx

    # version is part of the cache key: an INT8 answer must never be served for a PyTorch request
    assert len({ResNet50.version, ResNet50Onnx("onnx-fp32").version, ResNet50Onnx("onnx-int8").version}) == 3
    assert len({DistilBert.version, DistilBertOnnx("onnx-fp32").version, DistilBertOnnx("onnx-int8").version}) == 3


def test_onnx_versions_share_pre_and_postprocess():
    from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx

    # Queued items are preprocessed by the old version and run on the new one after a swap (activate in app/main.py)
    assert ResNet50Onnx.preprocess is ResNet50.preprocess and ResNet50Onnx.postprocess is ResNet50.postprocess
    assert DistilBertOnnx.preprocess is DistilBert.preprocess and DistilBertOnnx.postprocess is DistilBert.postprocess


def test_importing_app_sets_passive_omp_wait_policy():
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = {k: v for k, v in os.environ.items() if k != "OMP_WAIT_POLICY"}  # fresh process: this one already imported app
    out = subprocess.run([sys.executable, "-c", "import os, app; print(os.environ['OMP_WAIT_POLICY'])"],
                         env=env, cwd=Path(__file__).parents[1], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "PASSIVE"


def test_onnx_session_does_not_spin():
    from app.models.onnx_backend import session_options
    assert session_options().get_session_config_entry("session.intra_op.allow_spinning") == "0"
