FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/model-cache

# Non-root user. The model cache directory is created and owned by this user in
# the image, so a new named volume mounted at /model-cache inherits that
# ownership (Docker and Podman) and needs no host-side changes.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /model-cache \
    && chown appuser:appuser /model-cache

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

USER appuser

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
