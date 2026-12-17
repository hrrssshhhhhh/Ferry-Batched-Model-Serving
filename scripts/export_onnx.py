"""Export ResNet-50 and DistilBERT SST-2 to ONNX (fp32) and quantize them to INT8. Writes models/<name>/onnx-<precision>/model.onnx
(gitignored), which the ONNX Runtime backend loads (FERRY_BACKEND=onnx or onnx-int8).

- Exporter: torch.onnx.export with dynamo=True (the default and maintained path in this PyTorch), batch dim dynamic via
  dynamic_shapes; DistilBERT's sequence dim is dynamic too, for dynamic padding. Both models use the same exporter.
- INT8: ResNet-50 static (QDQ, per-channel weights, MinMax calibration on 100 Imagenette training images, never used
  in the accuracy check); DistilBERT dynamic (int8 weights, activation ranges computed per batch at run time).

Needs data/imagenette/calib from scripts/fetch_eval_data.py for the ResNet INT8 step.
Usage: uv run python -m scripts.export_onnx
"""
import contextlib
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quant_pre_process,
                                      quantize_dynamic, quantize_static)
from torch.export import Dim

from app.models.distilbert import DistilBert
from app.models.onnx_backend import onnx_path
from app.models.resnet import ResNet50

ROOT = Path(__file__).resolve().parent.parent
CALIB = ROOT / "data" / "imagenette" / "calib"
OPSET = 18


def export(module, args, path: Path, input_names, dynamic_shapes):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(module, args, str(path), dynamo=True, verbose=False, input_names=input_names, output_names=["logits"],
                      dynamic_shapes=dynamic_shapes, opset_version=OPSET,
                      external_data=False)  # both models are far below protobuf's 2 GB limit: keep one file
    print("wrote", path, f"{path.stat().st_size / 2**20:.0f} MB")


class Logits(torch.nn.Module):
    """DistilBERT returns a ModelOutput; export a plain logits tensor."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


class ImageReader(CalibrationDataReader):
    def __init__(self, model: ResNet50):
        files = sorted(CALIB.rglob("*.JPEG"))
        assert len(files) == 100, f"expected 100 calibration images in {CALIB}, found {len(files)}: run scripts.fetch_eval_data"
        # Batches of 10, preprocessed exactly as the server does.
        items = [model.preprocess(f.read_bytes()) for f in files]
        self.batches = iter([{"input": torch.stack(items[i:i + 10]).numpy()} for i in range(0, len(items), 10)])

    def get_next(self):
        return next(self.batches, None)


def main():
    torch.manual_seed(0)
    batch = Dim("batch", min=1, max=1024)

    resnet = ResNet50()
    resnet.load()
    export(resnet.model, (torch.randn(2, 3, 224, 224),), onnx_path("resnet50", "fp32"), ["input"], {"x": {0: batch}})

    bert = DistilBert()
    bert.load()
    seq = Dim("seq", min=2, max=512)
    ids = torch.tensor(bert.tokenizer(["a fine example", "another, longer example sentence"], padding=True)["input_ids"])
    shapes = {"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}}
    export(Logits(bert.model), (ids, torch.ones_like(ids)), onnx_path("distilbert", "fp32"),
           ["input_ids", "attention_mask"], shapes)

    # INT8: shape inference + graph cleanup first, as ORT recommends before quantizing.
    # chdir: a save inside ORT/ONNX quantization drops a 260 MB "<uuid1>.data" file into the current directory.
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        for name in ("distilbert", "resnet50"):
            pre, out = Path(tmp) / f"{name}.onnx", onnx_path(name, "int8")
            # ORT's symbolic shape pass fails on the exported DistilBERT graph ("Incomplete symbolic shape
            # inference"); skip it there. ONNX's own shape inference and the graph optimization still run.
            quant_pre_process(str(onnx_path(name, "fp32")), str(pre), skip_symbolic_shape=name == "distilbert")
            out.parent.mkdir(parents=True, exist_ok=True)
            if name == "distilbert":
                quantize_dynamic(pre, out, weight_type=QuantType.QInt8)
            else:  # U8 activations / S8 weights in QDQ form: ORT's recommended static setup for x86 CPUs
                quantize_static(pre, out, ImageReader(resnet), quant_format=QuantFormat.QDQ, per_channel=True,
                                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
            print("wrote", out, f"{out.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
