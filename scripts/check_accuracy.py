"""Phase 4 accuracy check: fp32 PyTorch vs ONNX Runtime fp32 vs ONNX Runtime INT8 on labelled samples.

- ResNet-50: Imagenette validation (3,925 images, 10 ImageNet classes), top-1 over all 1,000 classes.
- DistilBERT SST-2: SST-2 validation (872 sentences), positive/negative.
Each backend uses the server's own preprocess/predict code. Also reports how often each backend's top-1 agrees
with PyTorch's and the largest logit difference from PyTorch. Writes results/accuracy.csv.

Needs data/ from scripts.fetch_eval_data and models/ from scripts.export_onnx.
Usage: uv run python -m scripts.check_accuracy
"""
import csv
import json
from pathlib import Path

import torch

from app.models.distilbert import DistilBert
from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx
from app.models.resnet import ResNet50

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BATCH = 32
# Imagenette's 10 WordNet ids -> ImageNet-1k class index (names checked against torchvision categories).
WNID_TO_IDX = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
               "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
BACKENDS = {"resnet50": {"torch": ResNet50, "onnx-fp32": lambda: ResNet50Onnx("fp32"), "onnx-int8": lambda: ResNet50Onnx("int8")},
            "distilbert": {"torch": DistilBert, "onnx-fp32": lambda: DistilBertOnnx("fp32"),
                           "onnx-int8": lambda: DistilBertOnnx("int8")}}


def samples(model: str):
    if model == "resnet50":
        files = sorted((DATA / "imagenette" / "val").rglob("*.JPEG"))
        assert len(files) == 3925, f"{len(files)} images: run scripts.fetch_eval_data"
        return [f.read_bytes() for f in files], [WNID_TO_IDX[f.parent.name] for f in files]
    rows = [json.loads(line) for line in open(DATA / "sst2_validation.jsonl", encoding="utf-8")]
    return [r["sentence"] for r in rows], [r["label"] for r in rows]  # SST-2: 1 = positive = model index 1


def logits(m, raws) -> torch.Tensor:
    out = []
    for i in range(0, len(raws), BATCH):
        out.append(m.predict([m.preprocess(r) for r in raws[i:i + BATCH]]))
    return torch.cat(out)


def main():
    rows = []
    for model, backends in BACKENDS.items():
        raws, labels = samples(model)
        labels = torch.tensor(labels)
        ref = None
        for backend, make in backends.items():
            m = make()
            m.load()
            out = logits(m, raws).float()
            pred = out.argmax(dim=1)
            ref = out if ref is None else ref  # torch runs first
            rows.append({"model": model, "backend": backend, "n": len(labels),
                         "top1_acc": round((pred == labels).float().mean().item(), 4),
                         "agree_with_torch": round((pred == ref.argmax(dim=1)).float().mean().item(), 4),
                         "max_abs_logit_diff": round((out - ref).abs().max().item(), 4)})
            print(rows[-1], flush=True)
    with open(ROOT / "results" / "accuracy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
