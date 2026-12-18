"""Model registry. A model's versions are "torch" (the built-in PyTorch weights, always available) plus every folder
models/<name>/<version>/ that holds a manifest.json (written by scripts/export_onnx.py, e.g. onnx-fp32, onnx-int8).
Imports are lazy: onnx_backend pulls in ONNX Runtime and transformers, which app.main needs only once a model is
built or listed."""
from app.models.base import Model


def versions(name: str) -> list[str]:
    from app.models.onnx_backend import MODELS_DIR

    return ["torch"] + sorted(p.parent.name for p in (MODELS_DIR / name).glob("*/manifest.json") if p.parent.name != "torch")


def build(name: str, version: str) -> Model:
    """A new, not yet loaded model object for (name, version). Every version of a model is the same class or a
    subclass that keeps its preprocess, which the hot swap relies on (see activate in app/main.py)."""
    from app.models.distilbert import DistilBert
    from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx
    from app.models.resnet import ResNet50

    torch_cls, onnx_cls = {"resnet50": (ResNet50, ResNet50Onnx), "distilbert": (DistilBert, DistilBertOnnx)}[name]
    return torch_cls() if version == "torch" else onnx_cls(version)
