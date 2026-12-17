import io

import torch
from PIL import Image, UnidentifiedImageError
from torchvision.models import ResNet50_Weights, resnet50

from app.models.base import Model

# Pillow raises DecompressionBombError above 2x this (50 MP, ~150 MB decoded RGB); preprocess maps it
# to ValueError -> 400. Pillow's default is ~89 MP; 50 MP still admits any real phone photo.
Image.MAX_IMAGE_PIXELS = 25_000_000


class ResNet50(Model):
    name = "resnet50"
    input_kind = "file"
    version = ResNet50_Weights.DEFAULT.name  # e.g. IMAGENET1K_V2; follows the weights actually loaded

    def __init__(self):
        self.weights = ResNet50_Weights.DEFAULT
        self.transform = self.weights.transforms()  # no download needed
        self.model = None

    def load(self) -> None:
        self.model = resnet50(weights=self.weights).eval()

    def preprocess(self, raw: bytes) -> torch.Tensor:
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise ValueError("invalid image") from None
        return self.transform(img)

    def predict(self, batch: list[torch.Tensor]) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(torch.stack(batch))

    def postprocess(self, outputs: torch.Tensor) -> list[dict]:
        probs, idx = outputs.softmax(dim=1).topk(5, dim=1)
        cats = self.weights.meta["categories"]
        return [
            {"predictions": [{"label": cats[i], "score": p} for p, i in zip(ps.tolist(), ids.tolist())]}
            for ps, ids in zip(probs, idx)
        ]
