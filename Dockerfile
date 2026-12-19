FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME=/opt/cache/torch \
    HF_HOME=/opt/cache/hf \
    PYTHONUNBUFFERED=1

# Dependencies first: code edits do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Bake the PyTorch weights so `docker compose up` never downloads. Only app/ is needed to build and load them.
COPY app ./app
RUN python -c "from app.models.registry import build; [build(n, 'torch').load() for n in ('resnet50', 'distilbert')]" \
    && chmod -R a+rX /opt/cache

RUN useradd --system --no-create-home ferry
USER ferry
EXPOSE 8000

# One worker on purpose: live-swap state is per process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "512", "--timeout-graceful-shutdown", "30", "--timeout-keep-alive", "30"]
