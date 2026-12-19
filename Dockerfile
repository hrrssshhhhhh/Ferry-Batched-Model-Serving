FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME=/opt/cache/torch \
    HF_HOME=/opt/cache/hf \
    PYTHONUNBUFFERED=1

# Dependencies first: code edits do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Bake the weights before app code is copied, so code edits do not re-download them.
# MODEL_ID must match app/models/distilbert.py; ResNet uses torchvision's DEFAULT weights like app/models/resnet.py.
RUN python -c "from torchvision.models import ResNet50_Weights, resnet50; resnet50(weights=ResNet50_Weights.DEFAULT)" \
    && python -c "from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T; i='distilbert/distilbert-base-uncased-finetuned-sst-2-english'; T.from_pretrained(i); M.from_pretrained(i)" \
    && chmod -R a+rX /opt/cache
# Runtime never touches the network or writes the cache.
ENV HF_HUB_OFFLINE=1

COPY app ./app

RUN useradd --system --no-create-home ferry
USER ferry
EXPOSE 8000

# One worker on purpose: live-swap state is per process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "512", "--timeout-graceful-shutdown", "30", "--timeout-keep-alive", "30"]
