# Ferry: Batched Model Serving

A model-serving server built from scratch in Python. It takes requests from many users at once, groups them into batches with a hand-written dynamic batcher (size-or-timeout, modelled on Triton and Ray Serve), runs them through ResNet-50 and DistilBERT SST-2, and stays up under overload by returning 429 instead of queueing forever. Planned experiments measure what each design choice buys: batching vs no batching, best batch size, the latency cost of waiting, backpressure under 2× overload, and PyTorch vs ONNX Runtime vs INT8.

Status: Phase 2 done (dynamic batcher). Headline (repeated runs at 50 users): batching serves DistilBERT about 1.25x faster than a tuned unbatched server (140 vs 112 req/s); ResNet-50 on CPU is about 0.8x, i.e. slower, so no gain ([results](results/README.md)). Full plan: [docs/PLAN.md](docs/PLAN.md).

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

`FERRY_MODE=batched` (default) groups concurrent requests into one model call; `FERRY_MODE=naive` runs one call per request. Batched mode tunes with `FERRY_MAX_BATCH_SIZE` (default 8) and `FERRY_MAX_WAIT_MS` (default 5). Run batched with `FERRY_TORCH_THREADS` = server cores (one inference thread uses them all) and naive with `FERRY_TORCH_THREADS=1`.

Set `FERRY_SERIAL=1` (naive mode) to run one model call at a time, and `FERRY_TORCH_THREADS=N` to fix PyTorch's thread count.
