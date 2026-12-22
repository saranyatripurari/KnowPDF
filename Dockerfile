FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    OMP_THREAD_LIMIT=1 \
    OCR_ENABLED=true \
    OCR_BATCH_SIZE=1 \
    OCR_DPI=120 \
    EMBEDDING_BATCH_SIZE=8

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/app/ backend/app/
COPY frontend/ frontend/

RUN useradd --create-home --uid 10001 app \
    && chown -R app:app /app
USER app

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
