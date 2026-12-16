# Ferry: Batched Model Serving

A model-serving server built from scratch in Python. It takes requests from many users at once, groups them into batches with a hand-written dynamic batcher (size-or-timeout, modelled on Triton and Ray Serve), runs them through ResNet-50 and DistilBERT SST-2, and stays up under overload by returning 429 instead of queueing forever. Planned experiments measure what each design choice buys: batching vs no batching, best batch size, the latency cost of waiting, backpressure under 2× overload, and PyTorch vs ONNX Runtime vs INT8.

Status: Phase 0 (setup). Full plan: [docs/PLAN.md](docs/PLAN.md).

## Run locally

```bash
uv sync
uv run pytest
```
