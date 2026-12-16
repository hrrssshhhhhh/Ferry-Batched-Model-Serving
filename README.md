# Ferry: Batched Model Serving

A model-serving server built from scratch in Python. It takes requests from many users at once, groups them into batches with a hand-written dynamic batcher (size-or-timeout, modelled on Triton and Ray Serve), runs them through ResNet-50 and DistilBERT SST-2, and stays up under overload by returning 429 instead of queueing forever. Planned experiments measure what each design choice buys: batching vs no batching, best batch size, the latency cost of waiting, backpressure under 2× overload, and PyTorch vs ONNX Runtime vs INT8.

Status: Phase 1 done (naive unbatched server and baseline numbers in [results/README.md](results/README.md)). Full plan: [docs/PLAN.md](docs/PLAN.md).

## Run locally

```bash
uv sync
uv run pytest
```

Start the server (loads both models at startup):

```bash
uv run uvicorn app.main:app --port 8000
```

```bash
curl -F "file=@cat.jpg" localhost:8000/predict/resnet50
curl -H "Content-Type: application/json" -d '{"text": "I loved this movie"}' localhost:8000/predict/distilbert
curl localhost:8000/health
```

Set `FERRY_SERIAL=1` to run one model call at a time, and `FERRY_TORCH_THREADS=N` to fix PyTorch's thread count.
