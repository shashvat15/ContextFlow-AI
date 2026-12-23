FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app
COPY evals ./evals
COPY data/evals ./data/evals
RUN pip install --no-cache-dir ".[qdrant,agents,gateway,observability]" \
    && apt-get purge -y --auto-remove build-essential

RUN useradd --create-home --uid 10001 contextflow \
    && mkdir -p /app/.data \
    && chown -R contextflow:contextflow /app
USER contextflow

EXPOSE 8000 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
