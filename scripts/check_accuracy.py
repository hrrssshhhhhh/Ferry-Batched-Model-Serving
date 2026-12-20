"""Phase 4 accuracy check: fp32 PyTorch vs ONNX Runtime fp32 vs ONNX Runtime INT8 on labelled samples.

- ResNet-50: Imagenette validation (3,925 images, 10 ImageNet classes), top-1 over all 1,000 classes.
- DistilBERT SST-2: SST-2 validation (872 sentences), positive/negative.
Each backend uses the server's own preprocess/predict code, at batch 1 and batch 8 (the server's largest batch).
Batch size matters: ORT dynamic INT8 (DistilBERT) computes one activation scale per whole batch tensor, so a
sentence's answer can depend on its batch-mates and their padding. One row per (model, backend, batch):
- top1_acc; agree_with_torch / n_disagree: top-1 agreement with PyTorch at the same batch size;
- max_abs_logit_diff: largest logit difference from PyTorch at the same batch size;
- label_changes_vs_batch1: samples whose top-1 differs from the same backend at batch 1 (same input, different
  answer depending on batch-mates; 0 on batch 1 rows).
Writes results/accuracy.csv.

With --imagenetv2: ResNet-50 only, on ImageNet-V2 matched-frequency (10,000 images, all 1,000 classes; the INT8
calibration images come from Imagenette train, so none overlap), batch 8 only (Phase 4 found 0 batch-1 vs batch-8
label changes for ResNet-50 on every backend), plus top-5. Writes results/accuracy_imagenetv2.csv.

Needs data/ from scripts.fetch_eval_data (--imagenetv2 for the second mode) and models/ from scripts.export_onnx.
Usage: uv run python -m scripts.check_accuracy [--imagenetv2]
"""
import csv
import json
import sys
from pathlib import Path

import torch

from app.models.distilbert import DistilBert
from app.models.onnx_backend import DistilBertOnnx, ResNet50Onnx
from app.models.resnet import ResNet50

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BATCHES = (1, 8)  # 8 = FERRY_MAX_BATCH_SIZE default in app/main.py (and what start_server sets); keep 1 first
# Imagenette's 10 WordNet ids -> ImageNet-1k class index (names checked against torchvision categories).
WNID_TO_IDX = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
               "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
BACKENDS = {"resnet50": {"torch": ResNet50, "onnx-fp32": lambda: ResNet50Onnx("onnx-fp32"), "onnx-int8": lambda: ResNet50Onnx("onnx-int8")},
            "distilbert": {"torch": DistilBert, "onnx-fp32": lambda: DistilBertOnnx("onnx-fp32"),
                           "onnx-int8": lambda: DistilBertOnnx("onnx-int8")}}


def samples(model: str):
    if model == "imagenetv2":  # folder name = ImageNet-1k class index
        files = sorted((DATA / "imagenetv2").glob("*/*.jpeg"))
        assert len(files) == 10000, f"{len(files)} images: run scripts.fetch_eval_data --imagenetv2"
        return [f.read_bytes() for f in files], [int(f.parent.name) for f in files]
    if model == "resnet50":
        files = sorted((DATA / "imagenette" / "val").rglob("*.JPEG"))
        assert len(files) == 3925, f"{len(files)} images: run scripts.fetch_eval_data"
        return [f.read_bytes() for f in files], [WNID_TO_IDX[f.parent.name] for f in files]
    lines = (DATA / "sst2_validation.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    return [r["sentence"] for r in rows], [r["label"] for r in rows]  # SST-2: 1 = positive = model index 1


def logits(m, raws, batch: int) -> torch.Tensor:
    out = []
    for i in range(0, len(raws), batch):
        out.append(m.predict([m.preprocess(r) for r in raws[i:i + batch]]))
    return torch.cat(out)


def main_imagenetv2():
    raws, labels = samples("imagenetv2")
    labels = torch.tensor(labels)
    rows, ref = [], None
    for backend, make in BACKENDS["resnet50"].items():
        m = make()
        m.load()
        out = logits(m, raws, 8).float()
        pred = out.argmax(dim=1)
        ref = out if ref is None else ref  # torch runs first
        top5 = out.topk(5, dim=1).indices
        rows.append({"model": "resnet50", "dataset": "imagenetv2-matched-frequency", "backend": backend, "batch": 8,
                     "n": len(labels), "top1_acc": round((pred == labels).float().mean().item(), 4),
                     "top5_acc": round((top5 == labels[:, None]).any(dim=1).float().mean().item(), 4),
                     "agree_with_torch": round((pred == ref.argmax(dim=1)).float().mean().item(), 4),
                     "n_disagree": int((pred != ref.argmax(dim=1)).sum()),
                     "max_abs_logit_diff": round((out - ref).abs().max().item(), 4)})
        print(rows[-1], flush=True)
    with open(ROOT / "results" / "accuracy_imagenetv2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = []
    for model, backends in BACKENDS.items():
        raws, labels = samples(model)
        labels = torch.tensor(labels)
        ref = {}  # batch -> torch logits (torch runs first)
        for backend, make in backends.items():
            m = make()
            m.load()
            pred1 = None  # this backend's batch-1 top-1 (BATCHES starts with 1)
            for batch in BATCHES:
                out = logits(m, raws, batch).float()
                pred = out.argmax(dim=1)
                ref.setdefault(batch, out)
                pred1 = pred if pred1 is None else pred1
                torch_pred = ref[batch].argmax(dim=1)
                rows.append({"model": model, "backend": backend, "batch": batch, "n": len(labels),
                             "top1_acc": round((pred == labels).float().mean().item(), 4),
                             "agree_with_torch": round((pred == torch_pred).float().mean().item(), 4),
                             "n_disagree": int((pred != torch_pred).sum()),
                             "max_abs_logit_diff": round((out - ref[batch]).abs().max().item(), 4),
                             "label_changes_vs_batch1": int((pred != pred1).sum())})
                print(rows[-1], flush=True)
    with open(ROOT / "results" / "accuracy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main_imagenetv2() if "--imagenetv2" in sys.argv else main()
