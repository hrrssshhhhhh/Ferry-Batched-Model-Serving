"""ONNX Runtime backend against PyTorch. Needs the exported files: uv run python -m scripts.export_onnx"""
import io

import pytest
import torch
from PIL import Image

from app.models.distilbert import DistilBert
from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx, onnx_path, session
from app.models.resnet import ResNet50

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not all(onnx_path(n, f"onnx-{p}").exists() for n in ("resnet50", "distilbert")
                                                 for p in ("fp32", "int8")),
                                 reason="ONNX files missing: run `uv run python -m scripts.export_onnx`")]

# The long one (~900 tokens) is cut to 512 by preprocess: covers truncation at the dynamic seq bound (max 512).
TEXTS = ["Great.", "A wonderful, moving film. " * 150, "I loved this movie, it was wonderful and moving " * 3,
         "This was a terrible, boring film.", "An utterly dull, lifeless mess.", "A warm, funny and beautifully acted story."]


def images(n):
    out = []
    for seed in range(n):
        torch.manual_seed(seed)
        buf = io.BytesIO()
        Image.fromarray((torch.rand(256, 300, 3) * 255).byte().numpy()).save(buf, "PNG")
        out.append(buf.getvalue())
    return out


def loaded(m):
    m.load()
    return m


@pytest.fixture(scope="module")
def resnets():
    return loaded(ResNet50()), loaded(ResNet50Onnx("onnx-fp32")), loaded(ResNet50Onnx("onnx-int8"))


@pytest.fixture(scope="module")
def berts():
    return loaded(DistilBert()), loaded(DistilBertOnnx("onnx-fp32")), loaded(DistilBertOnnx("onnx-int8"))


@pytest.mark.parametrize("n", [1, 5])  # batch dim is dynamic: exported with batch 2
def test_resnet_onnx_fp32_matches_torch(resnets, n):
    pt, fp32, _ = resnets
    items = [pt.preprocess(b) for b in images(n)]
    ref, got = pt.predict(items), fp32.predict(items)
    assert got.shape == ref.shape == (n, 1000)
    assert torch.allclose(got, ref, atol=1e-3)
    assert len(fp32.postprocess(got)[0]["predictions"]) == 5


@pytest.mark.parametrize("n", [1, 5])
def test_distilbert_onnx_fp32_matches_torch(berts, n):
    pt, fp32, _ = berts
    items = [pt.preprocess(t) for t in TEXTS[:n]]  # mixed lengths: exercises padding + dynamic seq dim
    ref, got = pt.predict(items), fp32.predict(items)
    assert got.shape == ref.shape == (n, 2)
    assert torch.allclose(got, ref, atol=1e-4)


def test_distilbert_int8_same_labels(berts):
    pt, _, int8 = berts
    items = [pt.preprocess(t) for t in TEXTS]
    assert [r["label"] for r in int8.postprocess(int8.predict(items))] == [r["label"] for r in pt.postprocess(pt.predict(items))]


def test_threads_env_sets_ort_intra_op(monkeypatch):
    monkeypatch.setenv("FERRY_TORCH_THREADS", "3")
    assert session("resnet50", "onnx-fp32").get_session_options().intra_op_num_threads == 3


def test_resnet_int8_runs_batched(resnets):
    _, _, int8 = resnets
    out = int8.predict([int8.preprocess(b) for b in images(3)])
    assert out.shape == (3, 1000) and torch.isfinite(out).all()  # accuracy is checked by scripts.check_accuracy
