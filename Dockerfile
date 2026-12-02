# syntax=docker/dockerfile:1.7

# ==============================================================================
# Stage 1: Builder - install locked production dependencies with uv
# ==============================================================================
FROM python:3.11-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install third-party dependencies first to maximize Docker layer caching
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# Copy source package & install non-editably into /app/.venv
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable


# ==============================================================================
# Stage 2: Runtime - slim non-root image
# ==============================================================================
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH="/app/.cache/fastembed" \
    UPLOAD_DIR="/app/data/uploads" \
    API_HOST="0.0.0.0" \
    API_PORT="8000"

WORKDIR /app

# Create dedicated unprivileged user & writable runtime directories
RUN groupadd --system --gid 10001 raguser \
    && useradd --system --uid 10001 --gid 10001 --create-home --home-dir /home/raguser raguser \
    && mkdir -p /app/data/uploads /app/.cache/fastembed \
    && chown -R raguser:raguser /app /home/raguser

# Copy pre-built virtual environment from builder (with compiled bytecode)
COPY --from=builder --chown=raguser:raguser /app/.venv /app/.venv

USER raguser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "rag_engine.main:app", "--host", "0.0.0.0", "--port", "8000"]
