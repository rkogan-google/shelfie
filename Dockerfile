# Production container for Shelfie (Cloud Run & local Docker ready)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    SHELFIE_DB_PATH=/app/runtime/shelfie.db \
    SHELFIE_TRACE_FILE=/app/runtime/traces.jsonl

WORKDIR /app

# Create a dedicated non-root user and writable runtime directory for SQLite/traces.
RUN useradd --create-home --shell /usr/sbin/nologin shelfie \
    && mkdir -p /app/runtime \
    && chown -R shelfie:shelfie /app

COPY pyproject.toml README.md ./
COPY data/ ./data/
COPY shelfie/ ./shelfie/

RUN pip install --upgrade pip \
    && pip install . \
    && chown -R shelfie:shelfie /app

USER shelfie

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/list-apps', timeout=3)"

# Serves ADK FastAPI endpoints (plus optional Web UI) on $PORT for Cloud Run.
CMD ["sh", "-c", "exec adk api_server --host 0.0.0.0 --port ${PORT:-8080} --no-reload --with_ui ."]
