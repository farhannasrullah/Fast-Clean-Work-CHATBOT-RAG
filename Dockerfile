FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-ind tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV FASTEMBED_CACHE=/app/.fastembed_cache
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/app/.fastembed_cache')"

# Container: dengarkan semua antarmuka. Di belakang proxy platform (Railway, Nginx) set TRUST_PROXY=1.
ENV HOST=0.0.0.0
# Dokumen, index, dan log di satu folder: pasang volume persisten di /data supaya tidak hilang saat redeploy.
ENV DOCS_DIR=/data/docs INDEX_DIR=/data/.rag_index ARCHIVE_DIR=/data/docs_archive LOG_DIR=/data/logs

COPY . .
CMD ["python", "app.py"]
