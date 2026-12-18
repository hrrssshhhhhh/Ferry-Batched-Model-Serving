import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.models.base import Model

log = logging.getLogger(__name__)

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


class DistilBert(Model):
    name = "distilbert"
    input_kind = "text"
    version = MODEL_ID

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.id2label = None

    def load(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
        self.id2label = self.model.config.id2label

    def preprocess(self, raw: str) -> list[int]:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("empty text")
        return self.tokenizer(raw, truncation=True, max_length=512)["input_ids"]

    def predict(self, batch: list[list[int]]) -> torch.Tensor:
        # Pad to the longest item in this batch only (dynamic padding).
        padded = self.tokenizer.pad({"input_ids": batch}, return_tensors="pt")
        mask = padded["attention_mask"]
        log.debug("batch=%d padded_token_fraction=%.3f", len(batch), 1 - mask.sum().item() / mask.numel())
        with torch.inference_mode():
            return self.model(**padded).logits

    def postprocess(self, outputs: torch.Tensor) -> list[dict]:
        probs, idx = outputs.softmax(dim=1).max(dim=1)
        return [{"label": self.id2label[i], "score": p} for p, i in zip(probs.tolist(), idx.tolist())]
