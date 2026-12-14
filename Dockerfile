# Этап 1: сборка интерфейса на Vue
FROM node:24-slim AS web
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Этап 2: Python, CUDA-сборка torch и код сервиса
FROM python:3.14-slim

# gcc нужен Triton: при первом запуске он компилирует свой модуль запуска CUDA-ядер
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    USE_HUB_KERNELS=NO \
    TRITON_DEFAULT_FP_FUSION=1 \
    PATH=/app/.venv/bin:$PATH

# Кеш uv переживает пересборки, поэтому torch не скачивается заново
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
COPY --from=web /app/src/chemlit/static ./src/chemlit/static

# Кеш моделей Hugging Face и LiteParse: папка models/ проекта, подключается томом
ENV HF_HOME=/app/models \
    LITEPARSE_MODEL_DIR=/app/models/liteparse
EXPOSE 8000
