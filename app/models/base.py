import os
from abc import ABC, abstractmethod

import torch


def configure_torch_threads() -> int:
    """Apply FERRY_TORCH_THREADS if set; return the thread count actually in use."""
    value = os.environ.get("FERRY_TORCH_THREADS")
    if value:
        torch.set_num_threads(int(value))
    return torch.get_num_threads()


def set_thread_torch_threads(n: int) -> None:
    """Set the intra-op thread count of the calling thread only (OpenMP keeps it per thread)."""
    torch.set_num_threads(n)
    # ATen also stores n process-wide, and a thread's first torch op re-reads that global value. Reading the count
    # now does that first-op init here, so a later set_num_threads in another thread cannot override this one.
    torch.get_num_threads()


class Model(ABC):
    name: str
    version: str  # part of the cache key: change it whenever outputs for the same input can change
    input_kind: str  # "file" (multipart upload) or "text" (JSON {"text": ...})

    @abstractmethod
    def load(self) -> None:
        """Load weights and switch to eval mode. Called once at startup."""

    @abstractmethod
    def preprocess(self, raw):
        """One request's raw input -> one model-ready item. Raises ValueError on bad input."""

    @abstractmethod
    def predict(self, batch: list):
        """Run the model once over a list of items (length >= 1)."""

    @abstractmethod
    def postprocess(self, outputs) -> list[dict]:
        """One JSON-serialisable dict per input item, in order."""

    def run(self, raw) -> dict:
        return self.postprocess(self.predict([self.preprocess(raw)]))[0]
