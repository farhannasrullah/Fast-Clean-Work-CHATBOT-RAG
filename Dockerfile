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
COPY rag_quality.py .
RUN python -c "from rag_quality import load_reranker; assert load_reranker('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"

# Container: dengarkan semua antarmuka. Di belakang proxy platform (Railway, Nginx) set TRUST_PROXY=1.
ENV HOST=0.0.0.0
# Tanpa volume: dokumen, riwayat chat, dan umpan balik ada di Firestore; dokumen dimuat ulang dan di-index saat start.

COPY . .
CMD ["python", "app.py"]
