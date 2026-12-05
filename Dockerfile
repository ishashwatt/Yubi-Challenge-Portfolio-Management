FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN uv sync --extra dev --frozen

CMD ["sh", "-c", "uv run --frozen pytest && uv run --frozen python -m src.main --clients 50 --days 504 --seed 42 --output-dir /app/output"]
