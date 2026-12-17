"""ONNX Runtime backend: same preprocess/postprocess as the PyTorch models, only load() and predict() differ.
Model files come from scripts/export_onnx.py: models/<name>/onnx-<precision>/model.onnx."""
import os
from pathlib import Path

import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoTokenizer

from app.models.distilbert import MODEL_ID, DistilBert
from app.models.resnet import ResNet50

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
PRECISIONS = ("fp32", "int8")


def onnx_path(name: str, precision: str) -> Path:
    return MODELS_DIR / name / f"onnx-{precision}" / "model.onnx"


def session(name: str, precision: str) -> ort.InferenceSession:
    path = onnx_path(name, precision)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run python -m scripts.export_onnx` first")
    opts = ort.SessionOptions()
    # Same knob as PyTorch so both backends get the same cores. Set explicitly: ORT's default is one
    # thread per physical core, and with an explicit count it does not pin threads to cores itself.
    opts.intra_op_num_threads = int(os.environ.get("FERRY_TORCH_THREADS") or torch.get_num_threads())
    opts.inter_op_num_threads = 1  # sequential graph execution; one batch at a time per model anyway
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class ResNet50Onnx(ResNet50):
    def __init__(self, precision: str = "fp32"):
        super().__init__()
        self.precision = precision
        self.version = f"{ResNet50.version}-onnx-{precision}"  # INT8 outputs differ, so cache keys must too
        self.session = None

    def load(self) -> None:
        self.session = session(self.name, self.precision)

    def predict(self, batch: list[torch.Tensor]) -> torch.Tensor:
        return torch.from_numpy(self.session.run(None, {"input": torch.stack(batch).numpy()})[0])


class DistilBertOnnx(DistilBert):
    def __init__(self, precision: str = "fp32"):
        super().__init__()
        self.precision = precision
        self.version = f"{MODEL_ID}-onnx-{precision}"
        self.session = None

    def load(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.id2label = AutoConfig.from_pretrained(MODEL_ID).id2label
        self.session = session(self.name, self.precision)

    def predict(self, batch: list[list[int]]) -> torch.Tensor:
        padded = self.tokenizer.pad({"input_ids": batch}, return_tensors="np")  # dynamic padding, as in DistilBert
        feed = {"input_ids": padded["input_ids"].astype("int64"), "attention_mask": padded["attention_mask"].astype("int64")}
        return torch.from_numpy(self.session.run(None, feed)[0])
