FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root runtime user
RUN groupadd --system app && useradd --system --gid app app

COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts
COPY data/sample_runbooks ./data/sample_runbooks

ARG INSTALL_SCALE=false
RUN pip install --upgrade pip \
    && if [ "$INSTALL_SCALE" = "true" ]; then pip install ".[scale]"; else pip install .; fi \
    && mkdir -p /app/data/uploads \
    && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
