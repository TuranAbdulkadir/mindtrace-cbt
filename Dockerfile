# Production-ready stateless FastAPI image (zero torch/faiss at runtime)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY backend/app ./app
COPY backend/artifacts/clinical_rag ./artifacts/clinical_rag
COPY backend/artifacts/phase2_models ./artifacts/phase2_models
COPY backend/artifacts/onnx_embedder/model_int8.onnx ./artifacts/onnx_embedder/model_int8.onnx
COPY backend/artifacts/onnx_embedder/tokenizer.json ./artifacts/onnx_embedder/tokenizer.json

# HF Spaces defaults to port 7860; Render/Railway/Cloud Run inject $PORT
ENV PORT=7860
EXPOSE 7860 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
