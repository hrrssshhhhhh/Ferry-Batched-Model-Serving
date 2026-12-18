"""Model registry. A model's versions are "torch" (the built-in PyTorch weights, always available) plus every folder
models/<name>/<version>/ that holds a manifest.json (written by scripts/export_onnx.py, e.g. onnx-fp32, onnx-int8).
Imports are lazy: listing versions imports no model code, a torch version imports only the PyTorch model modules, and
only an ONNX version imports onnx_backend (ONNX Runtime)."""
from pathlib import Path

from app.models.base import Model

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def versions(name: str) -> list[str]:
    return ["torch"] + sorted(p.parent.name for p in (MODELS_DIR / name).glob("*/manifest.json") if p.parent.name != "torch")


def build(name: str, version: str) -> Model:
    """A new, not yet loaded model object for (name, version). Every version of a model is the same class or a
    subclass that keeps its preprocess, which the hot swap relies on (see activate in app/main.py)."""
    if version == "torch":
        from app.models.distilbert import DistilBert
        from app.models.resnet import ResNet50

        return {"resnet50": ResNet50, "distilbert": DistilBert}[name]()
    from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx

    return {"resnet50": ResNet50Onnx, "distilbert": DistilBertOnnx}[name](version)
