"""ONNX Runtime backend: same preprocess/postprocess as the PyTorch models, only load() and predict() differ.
Model files come from scripts/export_onnx.py: models/<name>/<version>/model.onnx plus manifest.json, where <version> is
the folder name (onnx-fp32, onnx-int8) and the manifest records which source weights the file was exported from."""
import json
import os
from pathlib import Path

import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoTokenizer

from app.models import registry
from app.models.distilbert import MODEL_ID, DistilBert
from app.models.resnet import ResNet50

EXPORT_HINT = "run `uv run python -m scripts.export_onnx`"


def onnx_path(name: str, version: str) -> Path:
    return registry.MODELS_DIR / name / version / "model.onnx"  # attribute lookup, so tests can patch registry.MODELS_DIR


def manifest_source(name: str, version: str, current: str) -> str:
    """Source weights the export came from; refuses an export made from other weights than the code loads now."""
    path = onnx_path(name, version).parent / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: re-{EXPORT_HINT}")
    source = json.loads(path.read_text(encoding="utf-8")).get("source")
    if source != current:
        raise RuntimeError(f"stale export: {path} says source {source!r}, the code loads {current!r}; re-{EXPORT_HINT}")
    return source


def session_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    # Same knob as PyTorch so both backends get the same cores. Set explicitly: ORT's default is one
    # thread per physical core, and with an explicit count it does not pin threads to cores itself.
    opts.intra_op_num_threads = int(os.environ.get("FERRY_TORCH_THREADS") or torch.get_num_threads())
    opts.inter_op_num_threads = 1  # sequential graph execution; one batch at a time per model anyway
    # Idle intra-op threads spin-wait by default and starved the image-decode threads on the same cores
    # (ResNet-50 INT8, 50 users: ~13.5 req/s at 100% CPU with spinning, 100-110 req/s without).
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return opts


def session(name: str, version: str) -> ort.InferenceSession:
    path = onnx_path(name, version)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: {EXPORT_HINT} first")
    return ort.InferenceSession(str(path), session_options(), providers=["CPUExecutionProvider"])


def load_onnx(m, current: str) -> None:
    """Manifest check first (no session is opened for a stale export), then the session and its thread count."""
    m.version = f"{manifest_source(m.name, m.folder, current)}-{m.folder}"
    m.session = session(m.name, m.folder)
    m.threads = m.session.get_session_options().intra_op_num_threads


class ResNet50Onnx(ResNet50):
    def __init__(self, folder: str = "onnx-fp32"):
        super().__init__()
        self.folder = folder  # models/<name>/<folder>/, e.g. onnx-fp32 or onnx-int8
        self.version = f"{ResNet50.version}-{self.folder}"  # INT8 outputs differ, so cache keys must too
        self.session = None
        self.threads = None

    def load(self) -> None:
        load_onnx(self, ResNet50.version)

    def predict(self, batch: list[torch.Tensor]) -> torch.Tensor:
        return torch.from_numpy(self.session.run(None, {"input": torch.stack(batch).numpy()})[0])


class DistilBertOnnx(DistilBert):
    def __init__(self, folder: str = "onnx-fp32"):
        super().__init__()
        self.folder = folder  # models/<name>/<folder>/, e.g. onnx-fp32 or onnx-int8
        self.version = f"{DistilBert.version}-{self.folder}"
        self.session = None
        self.threads = None

    def load(self) -> None:
        load_onnx(self, DistilBert.version)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.id2label = AutoConfig.from_pretrained(MODEL_ID).id2label

    def predict(self, batch: list[list[int]]) -> torch.Tensor:
        padded = self.tokenizer.pad({"input_ids": batch}, return_tensors="np")  # dynamic padding, as in DistilBert
        feed = {"input_ids": padded["input_ids"].astype("int64"), "attention_mask": padded["attention_mask"].astype("int64")}
        return torch.from_numpy(self.session.run(None, feed)[0])
